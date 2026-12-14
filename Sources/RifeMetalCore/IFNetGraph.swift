import Foundation
import Metal
import MetalPerformanceShaders
import MetalPerformanceShadersGraph
import CoreVideo

public enum IFNetError: Error {
    case dimensionsMismatch
    case textureAllocationFailed
    case commandBufferFailed(String)
    case invalidInternalScale(String)
}

/// Encapsulates the compiled IFNet executables and the runtime warp orchestration.
/// One instance is bound to a fixed (width, height, internalScale); rebuild for new
/// resolutions or new tiers.
public final class IFNetGraph {
    private var accumulationRounding: SIMD2<UInt32>?

    package let context: InferenceContext
    private let weights: WeightStore
    /// Full padded resolution (the output dims).
    private let width: Int
    private let height: Int
    /// Resolution at which IFNet stages run. Equal to (width, height) when internalScale == 1.
    private let internalWidth: Int
    private let internalHeight: Int
    private let internalScale: Double
    private let scaleList: [Int]
    private let textureCache: CVMetalTextureCache

    /// Pre-allocated buffer/texture pool — eliminates per-call GPU heap traffic.
    private let pool: BufferPool
    private var pair: (FrameSlot, FrameSlot)?

    package func makeSlot() throws -> FrameSlot {
        try FrameSlot(device: context.device, width: width, height: height,
                      intW: internalWidth, intH: internalHeight)
    }

    private func pairSlots() throws -> (FrameSlot, FrameSlot) {
        if let pair { return pair }
        let slots = try (makeSlot(), makeSlot())
        pair = slots
        return slots
    }

    /// Pairs an MPSGraphExecutable with the ordered list of placeholder tensors
    /// it was compiled against — required for deterministic input ordering at runtime.
    private struct CompiledStage {
        let executable: MPSGraphExecutable
        let feedIndices: [Int]
        let writesFeatures: Bool
    }

    private let stageExecutables: [CompiledStage]

    /// Pre-compiled encoder Head (img → 4-ch encoder features); run once per input image.
    private let encoderExecutable: MPSGraphExecutable

    /// Pre-compiled element-wise add for two [1, internalH, internalW, 4] flow tensors (fp16).
    private let addFlowExecutable: MPSGraphExecutable
    /// Pre-compiled element-wise add for two [1, internalH, internalW, 1] mask tensors (fp16).
    private let addMaskExecutable: MPSGraphExecutable


    public init(context: InferenceContext,
                weights: WeightStore,
                width: Int,
                height: Int,
                internalScale: Double = 1.0) throws {
        guard internalScale > 0.0 && internalScale <= 1.0 else {
            throw IFNetError.invalidInternalScale("internalScale must be in (0, 1], got \(internalScale)")
        }
        let intW = Int((Double(width) * internalScale).rounded(.toNearestOrAwayFromZero))
        let intH = Int((Double(height) * internalScale).rounded(.toNearestOrAwayFromZero))
        guard intW >= 32, intH >= 32, intW % 32 == 0, intH % 32 == 0 else {
            throw IFNetError.invalidInternalScale(
                "internalScale=\(internalScale) with padded \(width)x\(height) yields internal " +
                "\(intW)x\(intH); must be >=32 and multiple of 32 (caller's padding multiple should " +
                "be 32/internalScale)."
            )
        }

        self.context = context
        self.weights = weights
        self.width = width
        self.height = height
        self.internalWidth = intW
        self.internalHeight = intH
        self.internalScale = internalScale
        self.scaleList = weights.header.scaleList

        var cache: CVMetalTextureCache?
        let err = CVMetalTextureCacheCreate(
            kCFAllocatorDefault, nil,
            context.device, nil, &cache
        )
        guard err == kCVReturnSuccess, let cache else {
            throw IFNetError.textureAllocationFailed
        }
        self.textureCache = cache

        // Allocate the persistent buffer/texture pool before compiling executables so that
        // any out-of-memory error surfaces early (at warmup, not mid-inference).
        let pool = try BufferPool(
            device: context.device,
            internalWidth: intW, internalHeight: intH
        )
        self.pool = pool
        if ProcessInfo.processInfo.environment["RIFE_VERBOSE"] == "1" {
            let heapStatus = pool.heap != nil ? "MTLHeap" : "per-buffer fallback"
            let heapMB = pool.heap.map { Double($0.size) / 1024 / 1024 } ?? 0
            let msg: String
            if pool.heap != nil {
                msg = "[pool] \(width)×\(height) intScale=\(internalScale) " +
                      "alloc=\(heapStatus) heapSize=\(String(format: "%.1f", heapMB)) MB\n"
            } else {
                msg = "[pool] \(width)×\(height) intScale=\(internalScale) alloc=\(heapStatus)\n"
            }
            FileHandle.standardError.write(Data(msg.utf8))
        }

        // Compile encoder Head (once per IFNetGraph instance).
        self.encoderExecutable = try Self.compileEncoderHead(
            context: context,
            weights: weights,
            width: intW,
            height: intH
        )

        var execs: [CompiledStage] = []
        for (i, scale) in weights.header.scaleList.enumerated() {
            let stage = try Self.compileStageExecutable(
                context: context,
                weights: weights,
                stageIndex: i,
                scale: scale,
                width: intW,
                height: intH
            )
            execs.append(stage)
        }
        self.stageExecutables = execs

        self.addFlowExecutable = Self.compileAddExecutable(
            context: context,
            shape: [1, NSNumber(value: intH), NSNumber(value: intW), 4],
            name: "addFlow"
        )
        self.addMaskExecutable = Self.compileAddExecutable(
            context: context,
            shape: [1, NSNumber(value: intH), NSNumber(value: intW), 1],
            name: "addMask"
        )
        // 编译后只探测一次真实后端的舍入；未知行为保留原 graph，不能按设备猜测。
        if internalScale <= 0.5,
           let flow = Self.probeAdditionRounding(context: context, executable: addFlowExecutable, width: intW, height: intH, channels: 4),
           let mask = Self.probeAdditionRounding(context: context, executable: addMaskExecutable, width: intW, height: intH, channels: 1) {
            accumulationRounding = SIMD2(flow, mask)
        }
    }

    private static func probeAdditionRounding(context: InferenceContext, executable: MPSGraphExecutable,
                                              width: Int, height: Int, channels: Int) -> UInt32? {
        #if arch(arm64)
        let count = width * height * channels
        guard let a = context.device.makeBuffer(length: count * 2, options: .storageModeShared),
              let b = context.device.makeBuffer(length: count * 2, options: .storageModeShared),
              let output = context.device.makeBuffer(length: count * 2, options: .storageModeShared),
              let rawCommand = context.commandQueue.makeCommandBuffer() else { return nil }
        let ap = a.contents().bindMemory(to: UInt16.self, capacity: count)
        let bp = b.contents().bindMemory(to: UInt16.self, capacity: count)
        // 输入及符号模式每 63486 个元素完整重复；只计算一个周期，仍校验全部输出。
        let patternCount = min(count, 0x7bff * 2)
        var evenPattern = [UInt16](repeating: 0, count: patternCount)
        var awayPattern = [UInt16](repeating: 0, count: patternCount)
        for i in 0..<patternCount {
            ap[i] = UInt16((i * 73) % 0x7bff) | (i.isMultiple(of: 2) ? 0x8000 : 0)
            bp[i] = UInt16((i * 193 + 79) % 0x7bff) | (i.isMultiple(of: 3) ? 0x8000 : 0)
            let exact = Float(Float16(bitPattern: ap[i])) + Float(Float16(bitPattern: bp[i]))
            let even = Float16(exact).bitPattern
            var away = even
            let magnitude = abs(Float(Float16(bitPattern: even)))
            if magnitude < abs(exact), even & 0x7fff < 0x7bff {
                let next = Float(Float16(bitPattern: (even & 0x7fff) + 1))
                if abs(exact) == (magnitude + next) / 2 { away = even + 1 }
            }
            evenPattern[i] = even
            awayPattern[i] = away
        }
        var offset = patternCount
        while offset < count {
            let length = min(patternCount, count - offset)
            ap.advanced(by: offset).update(from: ap, count: length)
            bp.advanced(by: offset).update(from: bp, count: length)
            offset += length
        }
        let shape: [NSNumber] = [1, NSNumber(value: height), NSNumber(value: width), NSNumber(value: channels)]
        let command = MPSCommandBuffer(commandBuffer: rawCommand)
        _ = executable.encode(to: command,
                              inputs: [MPSGraphTensorData(a, shape: shape, dataType: .float16), MPSGraphTensorData(b, shape: shape, dataType: .float16)],
                              results: [MPSGraphTensorData(output, shape: shape, dataType: .float16)], executionDescriptor: nil)
        command.commit()
        command.waitUntilCompleted()
        guard command.commandBuffer.status == .completed else { return nil }
        let values = output.contents().bindMemory(to: UInt16.self, capacity: count)
        func matches(_ pattern: [UInt16]) -> Bool {
            pattern.withUnsafeBufferPointer { expected in
                var offset = 0
                while offset < count {
                    let length = min(patternCount, count - offset)
                    if memcmp(values.advanced(by: offset), expected.baseAddress!, length * 2) != 0 { return false }
                    offset += length
                }
                return true
            }
        }
        return matches(evenPattern) ? 0 : matches(awayPattern) ? 1 : nil
        #else
        // Intel 的 Swift 工具链不支持这些 Float16 转换，保留原 MPSGraph 累加路径。
        return nil
        #endif
    }

    /// Compiles a tiny element-wise addition graph for a fixed shape, ready to encode onto a command buffer.
    private static func compileAddExecutable(context: InferenceContext,
                                              shape: [NSNumber],
                                              name: String) -> MPSGraphExecutable {
        let g = MPSGraph()
        let a = g.placeholder(shape: shape, dataType: .float16, name: "\(name).a")
        let b = g.placeholder(shape: shape, dataType: .float16, name: "\(name).b")
        let sum = g.addition(a, b, name: "\(name).sum")
        let feeds: [MPSGraphTensor: MPSGraphShapedType] = [
            a: MPSGraphShapedType(shape: shape, dataType: .float16),
            b: MPSGraphShapedType(shape: shape, dataType: .float16),
        ]
        return g.compile(with: context.mpsGraphDevice,
                          feeds: feeds,
                          targetTensors: [sum],
                          targetOperations: nil,
                          compilationDescriptor: context.compilationDescriptor)
    }

    // MARK: - Encoder Head compilation

    /// Compiles the v4.25 encoder Head subgraph: img [1, intH, intW, 3] → feat [1, intH, intW, 4].
    /// Architecture: cnn0(stride 2) → cnn1(stride 1) → cnn2(stride 1) → cnn3(ConvTranspose stride 2).
    /// Net spatial effect: 2× down then 2× up → same spatial size as input.
    private static func compileEncoderHead(context: InferenceContext,
                                            weights: WeightStore,
                                            width: Int,
                                            height: Int) throws -> MPSGraphExecutable {
        let g = MPSGraph()

        let img = g.placeholder(shape: [1, NSNumber(value: height), NSNumber(value: width), 3],
                                 dataType: .float16, name: "img")

        func loadConst(name: String) throws -> MPSGraphTensor {
            guard let entry = weights.header.tensors.first(where: { $0.name == name }) else {
                throw WeightStoreError.tensorNotFound(name)
            }
            let bytes = try weights.tensorBytes(named: name)
            return g.constant(bytes, shape: entry.shape.map(NSNumber.init), dataType: .float16)
        }

        // cnn0: Conv2d(3→16, k=3, s=2, p=1) + LeakyReLU(0.2)
        let w0 = try loadConst(name: "encode.cnn0.weight")
        let b0 = try loadConst(name: "encode.cnn0.bias")
        var x = g.rifeConv2D(input: img, weight: w0, bias: b0, stride: 2, padding: 1,
                              name: "encode.cnn0")
        x = g.rifeLeakyReLU(input: x, negativeSlope: 0.2, name: "encode.cnn0.act")

        // cnn1: Conv2d(16→16, k=3, s=1, p=1) + LeakyReLU(0.2)
        let w1 = try loadConst(name: "encode.cnn1.weight")
        let b1 = try loadConst(name: "encode.cnn1.bias")
        x = g.rifeConv2D(input: x, weight: w1, bias: b1, stride: 1, padding: 1,
                          name: "encode.cnn1")
        x = g.rifeLeakyReLU(input: x, negativeSlope: 0.2, name: "encode.cnn1.act")

        // cnn2: Conv2d(16→16, k=3, s=1, p=1) + LeakyReLU(0.2)
        let w2 = try loadConst(name: "encode.cnn2.weight")
        let b2 = try loadConst(name: "encode.cnn2.bias")
        x = g.rifeConv2D(input: x, weight: w2, bias: b2, stride: 1, padding: 1,
                          name: "encode.cnn2")
        x = g.rifeLeakyReLU(input: x, negativeSlope: 0.2, name: "encode.cnn2.act")

        // cnn3: ConvTranspose2d(16→4, k=4, s=2, p=1). No activation.
        let w3 = try loadConst(name: "encode.cnn3.weight")
        let b3 = try loadConst(name: "encode.cnn3.bias")
        let out = g.rifeConvTranspose2D(input: x, weight: w3, bias: b3, stride: 2, padding: 1,
                                         name: "encode.cnn3")

        let feeds: [MPSGraphTensor: MPSGraphShapedType] = [
            img: MPSGraphShapedType(shape: img.shape!, dataType: .float16),
        ]
        return g.compile(with: context.mpsGraphDevice,
                          feeds: feeds,
                          targetTensors: [out],
                          targetOperations: nil,
                          compilationDescriptor: context.compilationDescriptor)
    }

    // MARK: - Stage executable compilation

    private static func compileStageExecutable(context: InferenceContext,
                                                weights: WeightStore,
                                                stageIndex: Int,
                                                scale: Int,
                                                width: Int,
                                                height: Int) throws -> CompiledStage {
        let g = MPSGraph()
        let mpsDevice = context.mpsGraphDevice

        // v4.25 channel layout:
        //   Stage 0: cat(img0[3], img1[3], f0[4], f1[4], t[1]) = 15 ch
        //            IFBlock receives this 15-ch input; conv0 in_ch = 15.
        //   Stage i>0: cat(warped0[3], warped1[3], wf0[4], wf1[4], t[1], mask[1], feat[8]) = 24 ch
        //              Append prev_flow [4] at the stage resolution → 28 ch.
        //
        // Placeholders are at IFNet *internal* resolution.

        let img0    = g.placeholder(shape: [1, NSNumber(value: height), NSNumber(value: width), 3],
                                     dataType: .float16, name: "img0")
        let img1    = g.placeholder(shape: [1, NSNumber(value: height), NSNumber(value: width), 3],
                                     dataType: .float16, name: "img1")
        let tTensor = g.placeholder(shape: [1, NSNumber(value: height), NSNumber(value: width), 1],
                                     dataType: .float16, name: "t")

        // Resize each channel group before concatenation. A full-size concat
        // wastes a 24-channel image for each coarse refinement stage.
        func resized(_ inputs: [MPSGraphTensor]) -> [MPSGraphTensor] {
            guard context.useGPUPlacement, scale != 1 else { return inputs }
            return inputs.map { g.rifeBilinearResize(input: $0, scaleFactor: 1 / Double(scale)) }
        }

        let blockInput: MPSGraphTensor
        let orderedInputs: [MPSGraphTensor]
        var prevFlowPlaceholder: MPSGraphTensor? = nil

        if stageIndex == 0 {
            let f0 = g.placeholder(shape: [1, NSNumber(value: height), NSNumber(value: width), 4],
                                    dataType: .float16, name: "f0")
            let f1 = g.placeholder(shape: [1, NSNumber(value: height), NSNumber(value: width), 4],
                                    dataType: .float16, name: "f1")
            // Concat order matches PyTorch: torch.cat((img0, img1, f0, f1, timestep), 1) in NCHW
            // which in NHWC is dim=3 concat: [img0, img1, f0, f1, t]
            blockInput = g.concatTensors(resized([img0, img1, f0, f1, tTensor]), dimension: 3,
                                          name: "stage0.concat")
            orderedInputs = [img0, img1, f0, f1, tTensor]
        } else {
            let warped0 = g.placeholder(shape: [1, NSNumber(value: height), NSNumber(value: width), 3],
                                         dataType: .float16, name: "warped0")
            let warped1 = g.placeholder(shape: [1, NSNumber(value: height), NSNumber(value: width), 3],
                                         dataType: .float16, name: "warped1")
            let wf0 = g.placeholder(shape: [1, NSNumber(value: height), NSNumber(value: width), 4],
                                     dataType: .float16, name: "wf0")
            let wf1 = g.placeholder(shape: [1, NSNumber(value: height), NSNumber(value: width), 4],
                                     dataType: .float16, name: "wf1")
            let prevMask = g.placeholder(shape: [1, NSNumber(value: height), NSNumber(value: width), 1],
                                          dataType: .float16, name: "prev_mask")
            let prevFeat = g.placeholder(shape: [1, NSNumber(value: height), NSNumber(value: width), 8],
                                          dataType: .float16, name: "prev_feat")
            let prevFlow = g.placeholder(shape: [1, NSNumber(value: height), NSNumber(value: width), 4],
                                          dataType: .float16, name: "prev_flow")
            var parts = resized([warped0, warped1, wf0, wf1, tTensor, prevMask, prevFeat])
            // The last stage already has full-resolution flow. Append it
            // directly rather than materializing a separate 24-channel concat.
            if scale == 1 && context.useGPUPlacement {
                parts.append(prevFlow)
            } else {
                prevFlowPlaceholder = prevFlow
            }
            blockInput = g.concatTensors(parts, dimension: 3, name: "stage\(stageIndex).concat")
            orderedInputs = [tTensor, warped0, warped1, wf0, wf1, prevMask, prevFeat, prevFlow]
        }

        let writesFeatures = !context.useGPUPlacement || stageIndex + 1 < weights.header.scaleList.count
        let blockBuilder = IFBlockBuilder(graph: g, weights: weights,
                                           prefix: "block\(stageIndex).")
        let (flow, mask, feat) = try blockBuilder.build(input: blockInput,
                                                         previousFlow: prevFlowPlaceholder,
                                                         compact: context.useGPUPlacement,
                                                         writesFeatures: writesFeatures,
                                                         scale: scale)

        let feeds = Dictionary(uniqueKeysWithValues: orderedInputs.map { tensor -> (MPSGraphTensor, MPSGraphShapedType) in
            (tensor, MPSGraphShapedType(shape: tensor.shape!, dataType: tensor.dataType))
        })

        let exec = g.compile(with: mpsDevice, feeds: feeds,
                             targetTensors: [flow, mask, feat].compactMap { $0 },
                             targetOperations: nil, compilationDescriptor: context.compilationDescriptor)
        let indices = try (exec.feedTensors ?? orderedInputs).map { tensor -> Int in
            guard let index = orderedInputs.firstIndex(where: { $0 === tensor }) else {
                throw IFNetError.dimensionsMismatch
            }
            return index
        }
        return CompiledStage(executable: exec, feedIndices: indices, writesFeatures: writesFeatures)
    }

    // MARK: - Inference orchestration

    public func run(previous: CVPixelBuffer, current: CVPixelBuffer,
                    output: CVPixelBuffer, timestep: Float = 0.5) throws {
        try runPair(previous: previous, current: current, timesteps: [timestep], outputs: [output])
    }

    package func runPair(previous: CVPixelBuffer, current: CVPixelBuffer,
                         timesteps: [Float], outputs: [CVPixelBuffer]) throws {
        guard outputs.count == timesteps.count else { throw IFNetError.dimensionsMismatch }
        let (a, b) = try pairSlots()
        try infer(previous: previous, curr: current, a: a, b: b,
                  timesteps: timesteps, destination: { outputs[$0] }, consume: { _, _ in })
    }

    private func complete(_ command: MPSCommandBuffer) throws {
        let last = command.commandBuffer
        command.commit()
        command.waitUntilCompleted()
        guard last.status == .completed else {
            throw IFNetError.commandBufferFailed(last.error?.localizedDescription ?? "GPU command failed")
        }
    }

    // Write the cache and warp texture in one pass. Only callers of the
    // original low-level API need a packed full-resolution copy at lower tiers.
    private func prepare(_ frame: CVPixelBuffer, slot: FrameSlot, on command: MPSCommandBuffer) throws {
        let binding = try PixelBufferConvert.binding(from: frame, textureCache: textureCache)
        command.commandBuffer.addCompletedHandler { _ in withExtendedLifetime((frame, binding.view)) {} }
        let texture = binding.texture
        guard let enc = command.commandBuffer.makeComputeCommandEncoder() else {
            throw IFNetError.commandBufferFailed("Input conversion encoder failed")
        }
        let conv = context.conversionKernels
        var scale: Float = 1
        var pack: UInt32 = slot.fullBuffer != nil || internalScale == 1 ? 1 : 0
        enc.setComputePipelineState(conv.paddedRGB)
        enc.setTexture(texture, index: 0)
        enc.setTexture(slot.full, index: 1)
        enc.setBuffer(slot.fullBuffer ?? slot.image, offset: 0, index: 0)
        enc.setBytes(&scale, length: 4, index: 1)
        enc.setBytes(&pack, length: 4, index: 2)
        dispatch2D(enc, conv.paddedRGB, gridW: width, gridH: height)
        if internalScale != 1 {
            scale = Float(1 / internalScale)
            pack = 1
            enc.setTexture(slot.rgb, index: 1)
            enc.setBuffer(slot.image, offset: 0, index: 0)
            enc.setBytes(&scale, length: 4, index: 1)
            enc.setBytes(&pack, length: 4, index: 2)
            dispatch2D(enc, conv.paddedRGB, gridW: internalWidth, gridH: internalHeight)
        }
        enc.endEncoding()
        encoderExecutable.encode(to: command, inputs: [slot.input], results: [slot.features], executionDescriptor: nil)
        try expand(slot, includeImages: false, on: command)
    }

    private func expand(_ slot: FrameSlot, includeImages: Bool, on command: MPSCommandBuffer) throws {
        guard let enc = command.commandBuffer.makeComputeCommandEncoder() else {
            throw IFNetError.commandBufferFailed("Warp source encoder failed")
        }
        let conv = context.conversionKernels
        if includeImages, let full = slot.fullBuffer {
            enc.setComputePipelineState(conv.rgbBufToRGBATex)
            enc.setBuffer(full, offset: 0, index: 0)
            enc.setTexture(slot.full, index: 0)
            dispatch2D(enc, conv.rgbBufToRGBATex, gridW: width, gridH: height)
            if internalScale != 1 {
                enc.setBuffer(slot.image, offset: 0, index: 0)
                enc.setTexture(slot.rgb, index: 0)
                dispatch2D(enc, conv.rgbBufToRGBATex, gridW: internalWidth, gridH: internalHeight)
            }
        }
        enc.setComputePipelineState(conv.rgba4BufToRGBATex)
        enc.setBuffer(slot.featureBuffer, offset: 0, index: 0)
        enc.setTexture(slot.featureTexture, index: 0)
        dispatch2D(enc, conv.rgba4BufToRGBATex, gridW: internalWidth, gridH: internalHeight)
        enc.endEncoding()
    }

    private func dispatch2D(_ enc: MTLComputeCommandEncoder, _ pipeline: MTLComputePipelineState,
                            gridW: Int, gridH: Int) {
        let w = pipeline.threadExecutionWidth
        let h = min(8, pipeline.maxTotalThreadsPerThreadgroup / w)
        enc.dispatchThreadgroups(MTLSize(width: (gridW+w-1)/w, height: (gridH+h-1)/h, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: w, height: h, depth: 1))
    }

    public func encodeFrame(frame: CVPixelBuffer, featBufOut: MTLBuffer,
                            imgIntBufOut: MTLBuffer, imgFullBufOut: MTLBuffer) throws {
        let slot = try pairSlots().0.binding(image: imgIntBufOut, full: imgFullBufOut, features: featBufOut)
        try encodeFrame(frame, into: slot)
    }

    package func encodeFrame(_ frame: CVPixelBuffer, into slot: FrameSlot) throws {
        guard let cb = context.commandQueue.makeCommandBuffer() else {
            throw IFNetError.commandBufferFailed("makeCommandBuffer failed")
        }
        defer { CVMetalTextureCacheFlush(textureCache, 0) }
        let command = MPSCommandBuffer(commandBuffer: cb)
        try prepare(frame, slot: slot, on: command)
        try complete(command)
    }

    // MARK: - Stream inference

    /// Stream inference with a cached previous frame.
    /// prev*Buf are caller-provided buffers populated from a prior encodeFrame
    /// or runStream call (no encoder runs on prev). Encoder runs only on curr,
    /// writing to curr*Buf. All 5 IFBlock stages, final warp+blend, and BGRA
    /// writeout share one prepared pair and finish each timestep in order.
    public func runStream(curr:           CVPixelBuffer,
                          prevFeatBuf:    MTLBuffer, currFeatBuf:    MTLBuffer,
                          prevImgIntBuf:  MTLBuffer, currImgIntBuf:  MTLBuffer,
                          prevImgFullBuf: MTLBuffer, currImgFullBuf: MTLBuffer,
                          timesteps:      [Float],
                          outputs:        [CVPixelBuffer]) throws {
        guard outputs.count == timesteps.count else { throw IFNetError.dimensionsMismatch }
        let slots = try pairSlots()
        let a = slots.0.binding(image: prevImgIntBuf, full: prevImgFullBuf, features: prevFeatBuf)
        let b = slots.1.binding(image: currImgIntBuf, full: currImgFullBuf, features: currFeatBuf)
        try infer(previous: nil, curr: curr, a: a, b: b,
                  timesteps: timesteps, destination: { outputs[$0] }, consume: { _, _ in })
    }

    package func infer(previous: CVPixelBuffer?, curr: CVPixelBuffer, a: FrameSlot, b: FrameSlot,
                          timesteps:      [Float],
                          destination: (Int) throws -> CVPixelBuffer,
                          consume: (Int, CVPixelBuffer) throws -> Void) throws {
        for t in timesteps {
            precondition(t > 0 && t < 1,
                         "timestep \(t) out of (0, 1)")
        }

        let verbose = ProcessInfo.processInfo.environment["RIFE_VERBOSE"] == "1"
        let dumpDir = ProcessInfo.processInfo.environment["RIFE_DUMP_DIR"]
        let benchStart = verbose ? DispatchTime.now() : nil
        defer {
            if verbose, let start = benchStart {
                let elapsedNs = DispatchTime.now().uptimeNanoseconds &- start.uptimeNanoseconds
                let ms = Double(elapsedNs) / 1_000_000
                FileHandle.standardError.write(Data(String(format: "[bench] stream inference: %.2f ms\n", ms).utf8))
            }
        }
        let profileStages = ProcessInfo.processInfo.environment["RIFE_PROFILE_STAGES"] == "1"
        let queue = context.commandQueue
        let conv = context.conversionKernels
        let p = pool

        let intW = internalWidth
        let intH = internalHeight

        defer { CVMetalTextureCacheFlush(textureCache, 0) }
        // 2. Tensor data wrappers.
        let flowShape:    [NSNumber] = [1, NSNumber(value: intH), NSNumber(value: intW), 4]
        let maskShape:    [NSNumber] = [1, NSNumber(value: intH), NSNumber(value: intW), 1]

        let img0IntTD = a.input, img1IntTD = b.input
        let f0TD = a.features, f1TD = b.features
        let tTD = pool.tensor(p.tBuf, 1)

        // Warped feature tensor-data (filled per-stage).
        let wf0TD = pool.tensor(p.stageWf0Buf, 4)
        let wf1TD = pool.tensor(p.stageWf1Buf, 4)

        // Flow/mask ping-pong accumulators.
        let flowAccTD_A = pool.tensor(p.flowAccBufA, 4)
        let maskAccTD_A = pool.tensor(p.maskAccBufA, 1)
        let flowAccTD_B = pool.tensor(p.flowAccBufB, 4)
        let maskAccTD_B = pool.tensor(p.maskAccBufB, 1)
        let flowRawTD   = pool.tensor(p.flowRawBuf, 4)
        let maskRawTD   = pool.tensor(p.maskRawBuf, 1)

        // Feat ping-pong accumulators.
        let featAccTD_A = pool.tensor(p.stageFeatBufA, 8)
        let featAccTD_B = pool.tensor(p.stageFeatBufB, 8)

        let stageWarped0TD = pool.tensor(p.stageWarped0Buf, 3)
        let stageWarped1TD = pool.tensor(p.stageWarped1Buf, 3)

        // MPSGraph may internally commit and continue between encodes.
        guard let cb = queue.makeCommandBuffer() else {
            throw IFNetError.commandBufferFailed("makeCommandBuffer failed")
        }
        var mpsCB = MPSCommandBuffer(commandBuffer: cb)

        var first = cb
        // Optional isolated stage timings. Fences perturb throughput, so this
        // is deliberately separate from ordinary release benchmarks.
        func mark(_ label: String) throws {
            let last = mpsCB.commandBuffer
            try complete(mpsCB)
            let ms = (last.gpuEndTime - first.gpuStartTime) * 1000
            FileHandle.standardError.write(Data(String(format: "[stage] %@ %.3f ms\n", label, ms).utf8))
            guard let next = queue.makeCommandBuffer() else { throw IFNetError.textureAllocationFailed }
            first = next
            mpsCB = MPSCommandBuffer(commandBuffer: next)
        }
        if let previous {
            try prepare(previous, slot: a, on: mpsCB)
        } else if a.fullBuffer != nil {
            // External callers provide only packed buffers, not texture caches.
            try expand(a, includeImages: true, on: mpsCB)
        }
        try prepare(curr, slot: b, on: mpsCB)

        if profileStages { try mark("prepare") }

        // Bound temporary graph resources to one timestep. The first command
        // includes both input encodes. Subsequent steps reuse the prepared data.
        for (outIdx, t) in timesteps.enumerated() {
            try autoreleasepool {
                let output = try destination(outIdx)
                let w = CVPixelBufferGetWidth(output), h = CVPixelBufferGetHeight(output)
                guard w <= width, h <= height else {
                    throw IFNetError.dimensionsMismatch
                }
                let binding = try PixelBufferConvert.binding(from: output, textureCache: textureCache)
                let outTex = binding.texture
                defer {
                    withExtendedLifetime(binding.view) {}
                    CVMetalTextureCacheFlush(textureCache, 0)
                }
                if outIdx > 0 {
                    guard let next = queue.makeCommandBuffer() else {
                        throw IFNetError.commandBufferFailed("per-timestep makeCommandBuffer failed")
                    }
                    first = next
                    mpsCB = MPSCommandBuffer(commandBuffer: next)
                }
                guard let fill = mpsCB.commandBuffer.makeComputeCommandEncoder() else {
                    throw IFNetError.commandBufferFailed("Timestep encoder failed")
                }
                var bits = HalfPrecision.floatToBits(t)
                fill.setComputePipelineState(conv.fillTimestep)
                fill.setBuffer(pool.tBuf, offset: 0, index: 0)
                fill.setBytes(&bits, length: 2, index: 1)
                // Both internal dimensions are multiples of 32.
                fill.dispatchThreadgroups(MTLSize(width: intW*intH/256, height: 1, depth: 1),
                                          threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                fill.endEncoding()

                var accFlowTD: MPSGraphTensorData? = nil
                var accMaskTD: MPSGraphTensorData? = nil
                var accFlowBuf: MTLBuffer? = nil
                var accMaskBuf: MTLBuffer? = nil
                var accFeatTD: MPSGraphTensorData? = nil
                var warped0IntTD: MPSGraphTensorData? = nil
                var warped1IntTD: MPSGraphTensorData? = nil
                var accIsInSlotA = true
                var featIsInSlotA = true

                for i in 0..<scaleList.count {
                    let stage = stageExecutables[i]

                    let outFeatTD: MPSGraphTensorData
                    if i == 0 {
                        outFeatTD = featAccTD_A
                    } else {
                        outFeatTD = featIsInSlotA ? featAccTD_B : featAccTD_A
                    }

                    let bindings = i == 0
                        ? [img0IntTD, img1IntTD, f0TD, f1TD, tTD]
                        : [tTD, warped0IntTD!, warped1IntTD!, wf0TD, wf1TD, accMaskTD!, accFeatTD!, accFlowTD!]
                    let inputs = stage.feedIndices.map { bindings[$0] }
                    var results = i == 0 ? [flowAccTD_A, maskAccTD_A] : [flowRawTD, maskRawTD]
                    if stage.writesFeatures { results.append(outFeatTD) }
                    stage.executable.encode(to: mpsCB, inputs: inputs, results: results, executionDescriptor: nil)

                    if i == 0 {
                        accFlowTD    = flowAccTD_A
                        accMaskTD    = maskAccTD_A
                        accFlowBuf   = p.flowAccBufA
                        accMaskBuf   = p.maskAccBufA
                        accFeatTD    = outFeatTD
                        accIsInSlotA = true
                        featIsInSlotA = true
                    } else {

                        guard let prevFlowTD = accFlowTD, let prevMaskTD = accMaskTD else {
                            throw IFNetError.dimensionsMismatch
                        }

                        let newFlowAccTD:  MPSGraphTensorData
                        let newMaskAccTD:  MPSGraphTensorData
                        let newFlowAccBuf: MTLBuffer
                        let newMaskAccBuf: MTLBuffer
                        if accIsInSlotA {
                            newFlowAccTD  = flowAccTD_B
                            newMaskAccTD  = maskAccTD_B
                            newFlowAccBuf = p.flowAccBufB
                            newMaskAccBuf = p.maskAccBufB
                        } else {
                            newFlowAccTD  = flowAccTD_A
                            newMaskAccTD  = maskAccTD_A
                            newFlowAccBuf = p.flowAccBufA
                            newMaskAccBuf = p.maskAccBufA
                        }

                        if var rounding = accumulationRounding {
                            guard let encoder = mpsCB.commandBuffer.makeComputeCommandEncoder() else {
                                throw IFNetError.commandBufferFailed("flow/mask accumulation encoder failed")
                            }
                            encoder.setComputePipelineState(conv.accumulateFlowMask)
                            encoder.setBuffer(accFlowBuf!, offset: 0, index: 0)
                            encoder.setBuffer(p.flowRawBuf, offset: 0, index: 1)
                            encoder.setBuffer(newFlowAccBuf, offset: 0, index: 2)
                            encoder.setBuffer(accMaskBuf!, offset: 0, index: 3)
                            encoder.setBuffer(p.maskRawBuf, offset: 0, index: 4)
                            encoder.setBuffer(newMaskAccBuf, offset: 0, index: 5)
                            var dimensions = SIMD2<UInt32>(UInt32(intW), UInt32(intH))
                            encoder.setBytes(&dimensions, length: MemoryLayout<SIMD2<UInt32>>.size, index: 6)
                            encoder.setBytes(&rounding, length: MemoryLayout<SIMD2<UInt32>>.size, index: 7)
                            dispatch2D(encoder, conv.accumulateFlowMask, gridW: intW, gridH: intH)
                            encoder.endEncoding()
                        } else {
                            _ = addFlowExecutable.encode(to: mpsCB,
                                                          inputs: [prevFlowTD, flowRawTD],
                                                          results: [newFlowAccTD],
                                                          executionDescriptor: nil)
                            _ = addMaskExecutable.encode(to: mpsCB,
                                                          inputs: [prevMaskTD, maskRawTD],
                                                          results: [newMaskAccTD],
                                                          executionDescriptor: nil)
                        }

                        accFlowTD    = newFlowAccTD
                        accMaskTD    = newMaskAccTD
                        accFlowBuf   = newFlowAccBuf
                        accMaskBuf   = newMaskAccBuf
                        accFeatTD    = outFeatTD
                        accIsInSlotA = !accIsInSlotA
                        featIsInSlotA = !featIsInSlotA
                    }

                    if profileStages { try mark("block\(i)") }
                    if let dumpDir = dumpDir {
                        let device = context.device
                        let intFlowBytes = intW * intH * 4 * 2
                        let intMaskBytes = intW * intH * 1 * 2
                        guard let flowStage = device.makeBuffer(length: intFlowBytes, options: .storageModeShared),
                              let maskStage = device.makeBuffer(length: intMaskBytes, options: .storageModeShared) else {
                            throw IFNetError.textureAllocationFailed
                        }
                        if let blitEnc = mpsCB.commandBuffer.makeBlitCommandEncoder() {
                            blitEnc.copy(from: accFlowBuf!, sourceOffset: 0,
                                         to: flowStage, destinationOffset: 0, size: intFlowBytes)
                            blitEnc.copy(from: accMaskBuf!, sourceOffset: 0,
                                         to: maskStage, destinationOffset: 0, size: intMaskBytes)
                            blitEnc.endEncoding()
                        }
                        try complete(mpsCB)
                        let flowStageTD = MPSGraphTensorData(flowStage, shape: flowShape, dataType: .float16)
                        let maskStageTD = MPSGraphTensorData(maskStage, shape: maskShape, dataType: .float16)
                        Self.dumpStageActivations(stageIndex: i,
                                                  flow: flowStageTD,
                                                  mask: maskStageTD,
                                                  dumpDir: dumpDir)
                        guard let cb2 = queue.makeCommandBuffer() else {
                            throw IFNetError.commandBufferFailed("dump: makeCommandBuffer failed")
                        }
                        mpsCB = MPSCommandBuffer(commandBuffer: cb2)
                    }

                    let isLastStage = (i == scaleList.count - 1)
                    if isLastStage { continue }

                    guard let enc = mpsCB.commandBuffer.makeComputeCommandEncoder() else {
                        throw IFNetError.commandBufferFailed("stage \(i) post-encoder failed")
                    }

                    enc.setComputePipelineState(conv.warpStage)
                    enc.setTextures([a.rgb, b.rgb, a.featureTexture, b.featureTexture], range: 0..<4)
                    enc.setBuffer(accFlowBuf, offset: 0, index: 0)
                    enc.setBuffer(p.stageWarped0Buf, offset: 0, index: 1)
                    enc.setBuffer(p.stageWarped1Buf, offset: 0, index: 2)
                    enc.setBuffer(p.stageWf0Buf, offset: 0, index: 3)
                    enc.setBuffer(p.stageWf1Buf, offset: 0, index: 4)
                    dispatch2D(enc, conv.warpStage, gridW: intW, gridH: intH)
                    enc.endEncoding()

                    if profileStages { try mark("warp\(i)") }
                    warped0IntTD = stageWarped0TD
                    warped1IntTD = stageWarped1TD
                }

                // 5. Final flow/mask + full-res warp + blend + writeout for THIS timestep.
                guard let _ = accFlowTD,
                      let _ = accMaskTD,
                      let finalFlowIntBuf = accFlowBuf else {
                    // Empty scale list: preserve the previous image.
                    guard let enc = mpsCB.commandBuffer.makeComputeCommandEncoder() else {
                        throw IFNetError.commandBufferFailed("Fallback encoder failed")
                    }
                    enc.setComputePipelineState(conv.copyRGB)
                    enc.setTexture(a.full, index: 0)
                    enc.setTexture(outTex, index: 1)
                    dispatch2D(enc, conv.copyRGB, gridW: w, gridH: h)
                    enc.endEncoding()
                    try complete(mpsCB)
                    return try consume(outIdx, output)
                }

                guard let resolvedMaskBuf = accMaskBuf else { throw IFNetError.dimensionsMismatch }

                // 6. Full-res warp + blend + BGRA writeout.

                guard let finalEnc = mpsCB.commandBuffer.makeComputeCommandEncoder() else {
                    throw IFNetError.commandBufferFailed("final warp encoder failed")
                }
                var size = SIMD2(UInt32(intW), UInt32(intH))
                var scale = Float(1 / internalScale)
                finalEnc.setComputePipelineState(conv.warpBlend)
                finalEnc.setTextures([a.full, b.full, outTex], range: 0..<3)
                finalEnc.setBuffer(finalFlowIntBuf, offset: 0, index: 0)
                finalEnc.setBuffer(resolvedMaskBuf, offset: 0, index: 1)
                finalEnc.setBytes(&size, length: 8, index: 2)
                finalEnc.setBytes(&scale, length: 4, index: 3)
                dispatch2D(finalEnc, conv.warpBlend, gridW: outTex.width, gridH: outTex.height)
                finalEnc.endEncoding()

                let last = mpsCB.commandBuffer
                try complete(mpsCB)
                if verbose || profileStages {
                    // MPSGraph can commit and continue. The last command alone
                    // accounts for only the final warp on recent macOS versions.
                    let ms = (last.gpuEndTime - first.gpuStartTime) * 1000
                    FileHandle.standardError.write(Data(String(format: "[bench] gpu_span=%.3f ms\n", ms).utf8))
                }
                try consume(outIdx, output)
            }
        }  // end per-timestep loop
    }

    // MARK: - Per-stage debug dump (gated by RIFE_DUMP_DIR env var)

    private static func tensorDataToFloat32(_ td: MPSGraphTensorData) -> [Float] {
        let shape = td.shape
        let elemCount = shape.reduce(1) { $0 * $1.intValue }
        var fp16 = [UInt16](repeating: 0, count: elemCount)
        td.mpsndarray().readBytes(&fp16, strideBytes: nil as UnsafeMutablePointer<Int>?)
        return fp16.map { HalfPrecision.bitsToFloat($0) }
    }

    private static func dumpStageActivations(stageIndex: Int,
                                              flow: MPSGraphTensorData,
                                              mask: MPSGraphTensorData,
                                              dumpDir: String) {
        let dir = URL(fileURLWithPath: dumpDir)
        let flowValues = tensorDataToFloat32(flow)
        let maskValues = tensorDataToFloat32(mask)

        let flowShape = flow.shape.map { $0.intValue }
        let maskShape = mask.shape.map { $0.intValue }

        let flowURL = dir.appendingPathComponent("stage\(stageIndex)_flow.npy")
        let maskURL = dir.appendingPathComponent("stage\(stageIndex)_mask.npy")

        try? writeNumpyFloat32(flowValues, shape: flowShape, to: flowURL)
        try? writeNumpyFloat32(maskValues, shape: maskShape, to: maskURL)
    }

    private static func writeNumpyFloat32(_ values: [Float], shape: [Int], to url: URL) throws {
        let header = "{'descr': '<f4', 'fortran_order': False, 'shape': (\(shape.map(String.init).joined(separator: ", ")))}"
        var headerStr = header
        let baseLen = 10 + headerStr.utf8.count + 1
        let padding = (64 - (baseLen % 64)) % 64
        headerStr.append(String(repeating: " ", count: padding))
        headerStr.append("\n")

        var data = Data()
        data.append(0x93)
        data.append(contentsOf: "NUMPY".utf8)
        data.append(0x01)
        data.append(0x00)
        let headerLenLE = UInt16(headerStr.utf8.count).littleEndian
        withUnsafeBytes(of: headerLenLE) { data.append(contentsOf: $0) }
        data.append(contentsOf: headerStr.utf8)
        values.withUnsafeBytes { rawBuf in
            data.append(contentsOf: rawBuf)
        }
        try data.write(to: url)
    }
}

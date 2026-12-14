import Foundation
import Metal
import MetalPerformanceShadersGraph

// MARK: - BufferPool

/// Fixed resolution scratch shared by serialized calls. Only the input slots
/// survive between stream pushes. All GPU allocations use private storage.
final class BufferPool {

    // MARK: Stored heap (optional)

    /// Owns the stage scratch allocations that fit. Frame slots are separate.
    let heap: MTLHeap?

    let tBuf: MTLBuffer
    private let dimensions: [NSNumber]
    private var tensors: [ObjectIdentifier: MPSGraphTensorData] = [:]

    // Cache only graph-owned buffers. External stream slots must be released
    // with their owner and can never be pinned by the graph.
    func tensor(_ buffer: MTLBuffer, _ channels: Int) -> MPSGraphTensorData {
        let key = ObjectIdentifier(buffer)
        if let data = tensors[key] { return data }
        let data = MPSGraphTensorData(buffer, shape: dimensions + [NSNumber(value: channels)],
                                      dataType: .float16)
        if let heap, buffer.heap === heap { tensors[key] = data }
        return data
    }

    // MARK: Per-stage flow/mask ping-pong (GPU-only)
    //
    // We run at most one stage at a time and commit all work before the next call, so we
    // can reuse a single pair of "raw" (stage output) buffers and a single pair of
    // "accumulator" buffers for every stage, plus a second accumulator pair for the addFlow/
    // addMask result so we never alias inputs with outputs.

    /// Raw flow output from current stage:    [1, intH, intW, 4]
    let flowRawBuf: MTLBuffer
    /// Raw mask output from current stage:    [1, intH, intW, 1]
    let maskRawBuf: MTLBuffer
    /// Accumulated flow (even stages / first):  [1, intH, intW, 4]
    let flowAccBufA: MTLBuffer
    /// Accumulated mask (even stages / first):  [1, intH, intW, 1]
    let maskAccBufA: MTLBuffer
    /// Accumulated flow (odd stages):           [1, intH, intW, 4]
    let flowAccBufB: MTLBuffer
    /// Accumulated mask (odd stages):           [1, intH, intW, 1]
    let maskAccBufB: MTLBuffer

    // MARK: Per-stage warp scratch (GPU-only, reused each non-last stage)

    /// Packed warped RGB output for source 0 at internal res:  [1, intH, intW, 3]
    let stageWarped0Buf: MTLBuffer
    /// Packed warped RGB output for source 1 at internal res:  [1, intH, intW, 3]
    let stageWarped1Buf: MTLBuffer

    // MARK: v4.25 encoder + feat propagation buffers (GPU-only, NHWC fp16)

    /// Per-stage feat output, ping-pong A:  [1, intH, intW, 8]
    let stageFeatBufA: MTLBuffer
    /// Per-stage feat output, ping-pong B:  [1, intH, intW, 8]
    let stageFeatBufB: MTLBuffer

    /// Per-stage warped f0 (4-ch) at internal res:  [1, intH, intW, 4]
    let stageWf0Buf: MTLBuffer
    /// Per-stage warped f1 (4-ch) at internal res:  [1, intH, intW, 4]
    let stageWf1Buf: MTLBuffer

    init(device: MTLDevice, internalWidth intW: Int, internalHeight intH: Int) throws {
        let intRGBBytes   = intW   * intH   * 3 * 2
        let intFlowBytes  = intW   * intH   * 4 * 2
        let intMaskBytes  = intW   * intH   * 1 * 2
        let intFeat4Bytes = intW   * intH   * 4 * 2  // 4-ch fp16 encoder/warped feat
        let intFeatBytes  = intW   * intH   * 8 * 2  // 8-ch fp16 per-stage feat ping-pong

        // All scratch is packed fp16. Include worst-case alignment for each
        // allocation, with no percentage reserve or unused texture slots.
        var heapSize = 0
        func reserveBuffers(_ length: Int, _ count: Int) {
            let req = device.heapBufferSizeAndAlign(length: length, options: .storageModePrivate)
            heapSize += count * (req.size + req.align - 1)
        }
        reserveBuffers(intMaskBytes, 4)  // timestep, raw and two accumulators
        reserveBuffers(intFlowBytes, 3)
        reserveBuffers(intRGBBytes, 2)
        reserveBuffers(intFeat4Bytes, 2)
        reserveBuffers(intFeatBytes, 2)

        // Try to create the heap; fall back gracefully if creation or any sub-alloc fails.
        var attemptedHeap: MTLHeap? = nil
        do {
            let heapDesc = MTLHeapDescriptor()
            heapDesc.size = heapSize
            heapDesc.storageMode = .private
            heapDesc.hazardTrackingMode = .tracked
            attemptedHeap = device.makeHeap(descriptor: heapDesc)
        }
        // (If makeHeap returns nil we just leave attemptedHeap = nil)

        // Helper: allocate a private buffer from heap, fall back to device if heap is nil or full.
        func makePrivateBuf(_ length: Int) -> MTLBuffer? {
            if let h = attemptedHeap,
               let b = h.makeBuffer(length: length, options: .storageModePrivate) {
                return b
            }
            return device.makeBuffer(length: length, options: .storageModePrivate)
        }

        dimensions = [1, NSNumber(value: intH), NSNumber(value: intW)]
        guard let timestep = makePrivateBuf(intMaskBytes) else { throw IFNetError.textureAllocationFailed }
        tBuf = timestep
        guard let _flowRawBuf  = makePrivateBuf(intFlowBytes),
              let _maskRawBuf  = makePrivateBuf(intMaskBytes),
              let _flowAccBufA = makePrivateBuf(intFlowBytes),
              let _maskAccBufA = makePrivateBuf(intMaskBytes),
              let _flowAccBufB = makePrivateBuf(intFlowBytes),
              let _maskAccBufB = makePrivateBuf(intMaskBytes) else {
            throw IFNetError.textureAllocationFailed
        }
        self.flowRawBuf  = _flowRawBuf
        self.maskRawBuf  = _maskRawBuf
        self.flowAccBufA = _flowAccBufA
        self.maskAccBufA = _maskAccBufA
        self.flowAccBufB = _flowAccBufB
        self.maskAccBufB = _maskAccBufB

        guard let _stageWarped0Buf  = makePrivateBuf(intRGBBytes),
              let _stageWarped1Buf  = makePrivateBuf(intRGBBytes) else {
            throw IFNetError.textureAllocationFailed
        }
        self.stageWarped0Buf = _stageWarped0Buf
        self.stageWarped1Buf = _stageWarped1Buf

        // v4.25 encoder + feat propagation buffers — sized at internal resolution.
        guard let _stageFeatBufA = makePrivateBuf(intFeatBytes),
              let _stageFeatBufB = makePrivateBuf(intFeatBytes),
              let _stageWf0Buf   = makePrivateBuf(intFeat4Bytes),
              let _stageWf1Buf   = makePrivateBuf(intFeat4Bytes)
        else { throw IFNetError.textureAllocationFailed }
        self.stageFeatBufA = _stageFeatBufA
        self.stageFeatBufB = _stageFeatBufB
        self.stageWf0Buf   = _stageWf0Buf
        self.stageWf1Buf   = _stageWf1Buf

        self.heap = attemptedHeap
    }
}

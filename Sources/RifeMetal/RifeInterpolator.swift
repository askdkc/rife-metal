import Foundation
import CoreVideo
import RifeMetalCore

public final class RifeInterpolator: @unchecked Sendable {

    private let context: InferenceContext
    private let weights: WeightStore
    private let qualityTier: RifeQualityTier
    internal let queue = DispatchQueue(label: "rife.metal.interpolator", qos: .userInitiated)
    internal var graph: IFNetGraph?
    let frames = FramePool()
    private var graphResolution: (Int, Int)?

    public init(configuration: RifeConfiguration) throws {
        do {
            self.context = try InferenceContext(preferredDevice: configuration.preferredDevice)
        } catch {
            throw RifeError.metalUnavailable
        }

        do {
            self.weights = try WeightStore(url: configuration.modelURL)
        } catch {
            throw RifeError.modelLoadFailed(String(describing: error))
        }

        self.qualityTier = configuration.qualityTier
    }

    public func interpolate(previous: CVPixelBuffer,
                            current:  CVPixelBuffer) throws -> CVPixelBuffer {
        let results = try interpolate(previous: previous, current: current, timesteps: [0.5])
        return results[0]
    }

    public func interpolate(previous: CVPixelBuffer,
                            current:  CVPixelBuffer,
                            timesteps: [Float]) throws -> [CVPixelBuffer] {
        guard !timesteps.isEmpty else {
            throw RifeError.invalidTimesteps("timesteps must not be empty")
        }
        for t in timesteps {
            guard t > 0.0, t < 1.0 else {
                throw RifeError.invalidTimesteps("timestep \(t) is out of (0, 1)")
            }
        }

        let prevW = CVPixelBufferGetWidth(previous)
        let prevH = CVPixelBufferGetHeight(previous)
        let currW = CVPixelBufferGetWidth(current)
        let currH = CVPixelBufferGetHeight(current)
        guard prevW == currW, prevH == currH else { throw RifeError.dimensionMismatch }

        let prevFmt = CVPixelBufferGetPixelFormatType(previous)
        let currFmt = CVPixelBufferGetPixelFormatType(current)
        let allowed: Set<OSType> = [kCVPixelFormatType_32BGRA, kCVPixelFormatType_32RGBA]
        guard allowed.contains(prevFmt), allowed.contains(currFmt) else {
            throw RifeError.unsupportedPixelFormat(allowed.contains(prevFmt) ? currFmt : prevFmt)
        }

        return try queue.sync {
            let graph = try graphForFrame(width: prevW, height: prevH)
            let outputs = try timesteps.map { _ in try frames.take(prevW, prevH) }
            try render(graph, previous, current, timesteps, outputs)
            return outputs
        }
    }

    public func interpolate(previous: CVPixelBuffer,
                            current:  CVPixelBuffer,
                            output:   CVPixelBuffer) throws {
        let prevW = CVPixelBufferGetWidth(previous)
        let prevH = CVPixelBufferGetHeight(previous)
        let currW = CVPixelBufferGetWidth(current)
        let currH = CVPixelBufferGetHeight(current)
        let outW  = CVPixelBufferGetWidth(output)
        let outH  = CVPixelBufferGetHeight(output)
        guard prevW == currW, prevH == currH, prevW == outW, prevH == outH else {
            throw RifeError.dimensionMismatch
        }

        let prevFmt = CVPixelBufferGetPixelFormatType(previous)
        let currFmt = CVPixelBufferGetPixelFormatType(current)
        let outFmt  = CVPixelBufferGetPixelFormatType(output)
        let allowed: Set<OSType> = [kCVPixelFormatType_32BGRA, kCVPixelFormatType_32RGBA]
        for format in [prevFmt, currFmt, outFmt] where !allowed.contains(format) {
            throw RifeError.unsupportedPixelFormat(format)
        }

        try queue.sync {
            let graph = try graphForFrame(width: prevW, height: prevH)
            try frames.withOutput(output) { target in
                try render(graph, previous, current, [0.5], [target])
            }
        }
    }

    private func render(_ graph: IFNetGraph, _ previous: CVPixelBuffer, _ current: CVPixelBuffer,
                        _ times: [Float], _ outputs: [CVPixelBuffer]) throws {
        do {
            try graph.runPair(previous: frames.input(previous), current: frames.input(current),
                              timesteps: times, outputs: outputs)
        } catch {
            throw RifeError.inferenceFailed(String(describing: error))
        }
    }

    private func graphForFrame(width: Int, height: Int) throws -> IFNetGraph {
        let m = qualityTier.paddingMultiple
        return try ensureGraph(width: (width + m - 1) / m * m, height: (height + m - 1) / m * m)
    }

    private func ensureGraph(width: Int, height: Int) throws -> IFNetGraph {
        if let g = graph, let res = graphResolution, res == (width, height) {
            return g
        }
        do {
            let g = try IFNetGraph(context: context, weights: weights,
                                   width: width, height: height,
                                   internalScale: qualityTier.internalScale)
            self.graph = g
            self.graphResolution = (width, height)
            return g
        } catch {
            throw RifeError.inferenceFailed(String(describing: error))
        }
    }

    /// Creates a stateful stream session locked to the given resolution.
    /// Throws if the underlying IFNetGraph or buffers cannot be allocated.
    public func makeStream(width: Int, height: Int) throws -> RifeStream {
        guard width > 0, height > 0 else {
            throw RifeError.dimensionMismatch
        }
        let graph = try queue.sync { try graphForFrame(width: width, height: height) }
        return RifeStream(interpolator: self, graph: graph, width: width, height: height, queue: queue)
    }
}

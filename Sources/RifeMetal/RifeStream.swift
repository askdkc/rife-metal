import Foundation
import CoreVideo
import RifeMetalCore

/// A stateful inference session for video streams. Caches the previous
/// frame's encoder Head output across consecutive push() calls.
///
/// Created via `RifeInterpolator.makeStream(width:height:)`. Not
/// thread-safe — caller must serialize push/reset on a single instance.
public final class RifeStream: @unchecked Sendable {

    public let width: Int
    public let height: Int

    // Parent's serial queue; all GPU work routes through this.
    internal let queue: DispatchQueue
    internal let graph: IFNetGraph
    internal let interpolator: RifeInterpolator   // strong; outlives stream

    private var slots: [FrameSlot] = []
    internal var prevSlot: Int = 0
    internal var hasCachedPrev: Bool = false

    internal init(interpolator: RifeInterpolator,
                  graph: IFNetGraph,
                  width: Int, height: Int,
                  queue: DispatchQueue) {
        self.interpolator = interpolator
        self.graph = graph
        self.width = width
        self.height = height
        self.queue = queue
    }

    /// Push a frame onto the stream.
    ///
    /// - First call after init or reset(): returns []. The frame is encoded
    ///   and cached as the prev frame for the next call. `timesteps` is
    ///   ignored.
    /// - Subsequent calls with non-empty `timesteps`: returns one
    ///   CVPixelBuffer per requested timestep, interpolated between the
    ///   previously-pushed frame and this one. Then this frame replaces
    ///   the cached prev for the next call.
    /// - Subsequent calls with empty `timesteps`: returns []. The frame is
    ///   encoded and replaces the cached prev (cache rebase) without
    ///   producing any output. Useful for skipping a frame in the stream
    ///   while keeping the cache fresh.
    public func push(_ frame: CVPixelBuffer,
                     timesteps: [Float]) throws -> [CVPixelBuffer] {
        var results: [CVPixelBuffer] = []
        try push(frame, timesteps: timesteps) { _, buffer in results.append(buffer) }
        return results
    }

    /// Consume on the serial inference queue. Do not call back into the
    /// interpolator here. Buffers may be retained by a bounded downstream sink.
    package func push(_ frame: CVPixelBuffer, timesteps: [Float],
                      consume: (Int, CVPixelBuffer) throws -> Void) throws {
        try pushFrame(frame, timesteps: timesteps, output: nil, consume: consume)
    }

    private func validate(_ frame: CVPixelBuffer) throws {
        guard CVPixelBufferGetWidth(frame) == width, CVPixelBufferGetHeight(frame) == height else {
            throw RifeError.dimensionMismatch
        }
        let format = CVPixelBufferGetPixelFormatType(frame)
        guard format == kCVPixelFormatType_32BGRA || format == kCVPixelFormatType_32RGBA else {
            throw RifeError.unsupportedPixelFormat(format)
        }
    }

    private func pushFrame(_ frame: CVPixelBuffer, timesteps: [Float],
                           output: CVPixelBuffer?,
                           consume: (Int, CVPixelBuffer) throws -> Void) throws {
        try validate(frame)
        if let output { try validate(output) }
        try queue.sync {
            try ensureCacheAllocated()
            let frames = interpolator.frames
            let input = try frames.input(frame)
            if !hasCachedPrev || timesteps.isEmpty {
                try encodeAndRotate(input)
                hasCachedPrev = true
                return
            }
            for t in timesteps where !(t > 0 && t < 1) {
                throw RifeError.invalidTimesteps("timestep \(t) is out of (0, 1)")
            }
            let writeSlot = 1 - prevSlot
            func run(_ target: CVPixelBuffer?) throws {
                try graph.infer(previous: nil, curr: input, a: slots[prevSlot], b: slots[writeSlot],
                                timesteps: timesteps,
                                destination: { _ in try target ?? frames.take(width, height) },
                                consume: consume)
            }
            if let output {
                try frames.withOutput(output) { try run($0) }
            } else {
                try run(nil)
            }
            prevSlot = writeSlot
        }
    }

    /// Convenience: t = 0.5 only. First call returns nil.
    public func push(_ frame: CVPixelBuffer) throws -> CVPixelBuffer? {
        let outs = try push(frame, timesteps: [0.5])
        return outs.first
    }

    /// Push a frame, writing the t=0.5 midframe into `output`.
    ///
    /// - First call after init or reset(): returns `false`; `output` is left
    ///   untouched. The frame is encoded and cached as the prev for the next call.
    /// - Subsequent calls: writes the midframe into `output` and returns `true`.
    ///   This frame replaces the cached prev for the next call.
    ///
    /// `frame` and `output` must have dims equal to the stream's locked
    /// `(width, height)` and BGRA/RGBA pixel format. Otherwise throws
    /// `RifeError.dimensionMismatch` or `RifeError.unsupportedPixelFormat`.
    public func push(_ frame: CVPixelBuffer,
                     into output: CVPixelBuffer) throws -> Bool {
        var emitted = false
        try pushFrame(frame, timesteps: [0.5], output: output) { _, _ in emitted = true }
        return emitted
    }

    /// Drop the previous frame but retain the ping-pong buffers for reuse.
    public func reset() {
        queue.sync { hasCachedPrev = false }
    }

    private func encodeAndRotate(_ frame: CVPixelBuffer) throws {
        let writeSlot = 1 - prevSlot
        try graph.encodeFrame(frame, into: slots[writeSlot])
        prevSlot = writeSlot
    }

    private func ensureCacheAllocated() throws {
        if slots.isEmpty { slots = try [graph.makeSlot(), graph.makeSlot()] }
    }
}

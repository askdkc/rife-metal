import Accelerate
import CoreVideo
import Foundation

/// Confined to the interpolator queue. Core Video recycles a surface only when
/// both the GPU and the final consumer have released their references.
package final class FramePool {
    package init() {}
    private var pool: CVPixelBufferPool?
    private var size = (0, 0)

    func take(_ width: Int, _ height: Int) throws -> CVPixelBuffer {
        if size != (width, height) {
            let attrs: [String: Any] = [
                kCVPixelBufferWidthKey as String: width,
                kCVPixelBufferHeightKey as String: height,
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
                kCVPixelBufferMetalCompatibilityKey as String: true,
                kCVPixelBufferIOSurfacePropertiesKey as String: [:] as NSDictionary
            ]
            var newPool: CVPixelBufferPool?
            guard CVPixelBufferPoolCreate(nil, nil, attrs as CFDictionary, &newPool) == kCVReturnSuccess else {
                throw RifeError.inferenceFailed("Cannot create pixel buffer pool")
            }
            pool = newPool
            size = (width, height)
        }
        var frame: CVPixelBuffer?
        guard let pool, CVPixelBufferPoolCreatePixelBuffer(nil, pool, &frame) == kCVReturnSuccess,
              let frame else { throw RifeError.inferenceFailed("Cannot allocate frame") }
        return frame
    }

    func input(_ frame: CVPixelBuffer) throws -> CVPixelBuffer {
        if CVPixelBufferGetIOSurface(frame) != nil { return frame }
        let staged = try take(CVPixelBufferGetWidth(frame), CVPixelBufferGetHeight(frame))
        try copy(frame, to: staged)
        return staged
    }

    func withOutput(_ output: CVPixelBuffer, render: (CVPixelBuffer) throws -> Void) throws {
        if CVPixelBufferGetIOSurface(output) != nil {
            try render(output)
        } else {
            let staged = try take(CVPixelBufferGetWidth(output), CVPixelBufferGetHeight(output))
            try render(staged)
            try copy(staged, to: output)
        }
    }

    /// Fallback for caller-owned memory without a Metal texture view.
    private func copy(_ src: CVPixelBuffer, to dst: CVPixelBuffer) throws {
        guard CVPixelBufferLockBaseAddress(src, .readOnly) == kCVReturnSuccess else {
            throw RifeError.inferenceFailed("Cannot lock source")
        }
        defer { CVPixelBufferUnlockBaseAddress(src, .readOnly) }
        guard CVPixelBufferLockBaseAddress(dst, []) == kCVReturnSuccess else {
            throw RifeError.inferenceFailed("Cannot lock destination")
        }
        defer { CVPixelBufferUnlockBaseAddress(dst, []) }
        func view(_ frame: CVPixelBuffer) -> vImage_Buffer {
            vImage_Buffer(data: CVPixelBufferGetBaseAddress(frame),
                          height: vImagePixelCount(CVPixelBufferGetHeight(frame)),
                          width: vImagePixelCount(CVPixelBufferGetWidth(frame)),
                          rowBytes: CVPixelBufferGetBytesPerRow(frame))
        }
        var a = view(src), b = view(dst)
        let status = CVPixelBufferGetPixelFormatType(src) == CVPixelBufferGetPixelFormatType(dst)
            ? vImageCopyBuffer(&a, &b, 4, vImage_Flags(kvImageNoFlags))
            : vImagePermuteChannels_ARGB8888(&a, &b, [2, 1, 0, 3], vImage_Flags(kvImageNoFlags))
        guard status == kvImageNoError else { throw RifeError.inferenceFailed("Frame copy failed") }
    }
}

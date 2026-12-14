import Foundation
import CoreGraphics
import CoreVideo
import ImageIO

public extension RifeInterpolator {

    func interpolate(previous: CGImage, current: CGImage) throws -> CGImage {
        try interpolate(previous: previous, current: current, timesteps: [0.5])[0]
    }

    func interpolate(previous: CGImage, current: CGImage,
                     timesteps: [Float]) throws -> [CGImage] {
        let (prevPB, currPB) = try queue.sync {
            try (cgImageToPixelBuffer(previous, pool: frames), cgImageToPixelBuffer(current, pool: frames))
        }
        let outs = try interpolate(previous: prevPB, current: currPB, timesteps: timesteps)
        return try outs.map { try pixelBufferToCGImage($0) }
    }
}

package func cgImageToPixelBuffer(_ image: CGImage, pool: FramePool = FramePool()) throws -> CVPixelBuffer {
    let width = image.width
    let height = image.height
    let buffer = try pool.take(width, height)
    guard CVPixelBufferLockBaseAddress(buffer, []) == kCVReturnSuccess else {
        throw RifeError.inferenceFailed("Cannot lock input image")
    }
    defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
    guard let base = CVPixelBufferGetBaseAddress(buffer) else {
        throw RifeError.inferenceFailed("CVPixelBufferGetBaseAddress failed")
    }
    let cs = CGColorSpace(name: CGColorSpace.sRGB)!
    let bitmapInfo: UInt32 = CGImageAlphaInfo.premultipliedFirst.rawValue
                            | CGBitmapInfo.byteOrder32Little.rawValue
    guard let ctx = CGContext(data: base,
                              width: width,
                              height: height,
                              bitsPerComponent: 8,
                              bytesPerRow: CVPixelBufferGetBytesPerRow(buffer),
                              space: cs,
                              bitmapInfo: bitmapInfo) else {
        throw RifeError.inferenceFailed("CGContext init failed")
    }
    ctx.setBlendMode(.copy)
    ctx.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
    return buffer
}

package func pixelBufferToCGImage(_ buffer: CVPixelBuffer) throws -> CGImage {
    guard CVPixelBufferLockBaseAddress(buffer, .readOnly) == kCVReturnSuccess else {
        throw RifeError.inferenceFailed("Cannot lock image")
    }
    let row = CVPixelBufferGetBytesPerRow(buffer)
    let height = CVPixelBufferGetHeight(buffer)
    let retained = Unmanaged.passRetained(buffer)
    // The provider owns the read lock. Core Video cannot recycle the surface
    // until the last consumer releases its CGImage.
    guard let base = CVPixelBufferGetBaseAddress(buffer),
          let provider = CGDataProvider(dataInfo: retained.toOpaque(), data: base, size: row * height,
                                        releaseData: { info, _, _ in
              let frame = Unmanaged<CVPixelBuffer>.fromOpaque(info!).takeRetainedValue()
              CVPixelBufferUnlockBaseAddress(frame, .readOnly)
          }) else {
        CVPixelBufferUnlockBaseAddress(buffer, .readOnly)
        retained.release()
        throw RifeError.inferenceFailed("Cannot create image provider")
    }
    let flags = CGBitmapInfo.byteOrder32Little.union(CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedFirst.rawValue))
    guard let image = CGImage(width: CVPixelBufferGetWidth(buffer), height: height,
                              bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: row,
                              space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: flags,
                              provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent)
    else { throw RifeError.inferenceFailed("Cannot create output image") }
    return image
}

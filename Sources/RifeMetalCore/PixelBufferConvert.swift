import Foundation
import CoreVideo
import Metal

/// Helpers for binding CVPixelBuffer / MTLTexture to MPSGraphTensorData.
public enum PixelBufferConvert {

    /// Creates an MTLTexture view of a CVPixelBuffer (BGRA8 or RGBA8). Caller retains the buffer.
    public static func makeTexture(from pixelBuffer: CVPixelBuffer,
                                    textureCache: CVMetalTextureCache) throws -> MTLTexture {
        try binding(from: pixelBuffer, textureCache: textureCache).texture
    }

    // Retain the Core Video view itself until the enclosing command completes.
    static func binding(from pixelBuffer: CVPixelBuffer, textureCache: CVMetalTextureCache)
        throws -> (view: CVMetalTexture, texture: MTLTexture) {
        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        var cvTex: CVMetalTexture?
        let err = CVMetalTextureCacheCreateTextureFromImage(
            kCFAllocatorDefault,
            textureCache,
            pixelBuffer,
            nil,
            CVPixelBufferGetPixelFormatType(pixelBuffer) == kCVPixelFormatType_32RGBA ? .rgba8Unorm : .bgra8Unorm,
            width, height, 0,
            &cvTex
        )
        guard err == kCVReturnSuccess, let cvTex,
              let tex = CVMetalTextureGetTexture(cvTex) else {
            throw NSError(domain: "PixelBufferConvert", code: Int(err),
                          userInfo: [NSLocalizedDescriptionKey: "CVMetalTextureCacheCreateTextureFromImage failed"])
        }
        return (cvTex, tex)
    }

    /// Allocates an output CVPixelBuffer (BGRA8 or RGBA8) of the given size, Metal-compatible.
    public static func makeOutputPixelBuffer(width: Int, height: Int) throws -> CVPixelBuffer {
        let attrs: [String: Any] = [
            kCVPixelBufferPixelFormatTypeKey as String: Int(kCVPixelFormatType_32BGRA),
            kCVPixelBufferWidthKey as String: width,
            kCVPixelBufferHeightKey as String: height,
            kCVPixelBufferMetalCompatibilityKey as String: true,
            kCVPixelBufferIOSurfacePropertiesKey as String: [:] as [String: Any],
        ]
        var buffer: CVPixelBuffer?
        let err = CVPixelBufferCreate(kCFAllocatorDefault,
                                      width, height,
                                      kCVPixelFormatType_32BGRA,
                                      attrs as CFDictionary,
                                      &buffer)
        guard err == kCVReturnSuccess, let buffer else {
            throw NSError(domain: "PixelBufferConvert", code: Int(err),
                          userInfo: [NSLocalizedDescriptionKey: "CVPixelBufferCreate failed"])
        }
        return buffer
    }
}

import Metal
import MetalPerformanceShadersGraph

/// Own the graph bindings and sampler textures together. Each stream has
/// two independent slots, including when streams share the same executable.
package struct FrameSlot {
    let image, featureBuffer: MTLBuffer
    let input, features: MPSGraphTensorData
    let rgb, full, featureTexture: MTLTexture
    let fullBuffer: MTLBuffer?

    init(device: MTLDevice, width: Int, height: Int, intW: Int, intH: Int) throws {
        func texture(_ w: Int, _ h: Int) throws -> MTLTexture {
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float,
                                                              width: w, height: h, mipmapped: false)
            d.usage = [.shaderRead, .shaderWrite]
            d.storageMode = .private
            guard let tex = device.makeTexture(descriptor: d) else { throw IFNetError.textureAllocationFailed }
            return tex
        }
        guard let image = device.makeBuffer(length: intW * intH * 6, options: .storageModePrivate),
              let features = device.makeBuffer(length: intW * intH * 8, options: .storageModePrivate) else {
            throw IFNetError.textureAllocationFailed
        }
        let rgb = try texture(intW, intH)
        try self.init(image: image, features: features, fullBuffer: nil, rgb: rgb,
                      full: width == intW && height == intH ? rgb : texture(width, height),
                      featureTexture: texture(intW, intH))
    }

    /// Legacy low-level callers own the packed buffers. Never cache those bindings.
    func binding(image: MTLBuffer, full: MTLBuffer, features: MTLBuffer) -> FrameSlot {
        FrameSlot(image: image, features: features, fullBuffer: full, rgb: rgb,
                  full: self.full, featureTexture: featureTexture)
    }

    private init(image: MTLBuffer, features: MTLBuffer, fullBuffer: MTLBuffer?,
                 rgb: MTLTexture, full: MTLTexture, featureTexture: MTLTexture) {
        self.image = image
        self.featureBuffer = features
        self.fullBuffer = fullBuffer
        self.rgb = rgb
        self.full = full
        self.featureTexture = featureTexture
        let shape: [NSNumber] = [1, NSNumber(value: rgb.height), NSNumber(value: rgb.width)]
        input = MPSGraphTensorData(image, shape: shape + [3], dataType: .float16)
        self.features = MPSGraphTensorData(features, shape: shape + [4], dataType: .float16)
    }
}

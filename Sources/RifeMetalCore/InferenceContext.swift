import Foundation
import Metal
import MetalPerformanceShadersGraph

public enum InferenceContextError: Error {
    case noMetalDevice
    case commandQueueCreationFailed
}

public final class InferenceContext {
    public let device: MTLDevice
    public let commandQueue: MTLCommandQueue
    public let graph: MPSGraph
    public let warpKernel: BackwardWarpKernel
    public let conversionKernels: ConversionKernels
    public let mpsGraphDevice: MPSGraphDevice

    // Level 1 can split each stage between GPU and ANE, forcing large
    // transfers at every boundary. Keep one GPU timeline on Apple Silicon.
    let useGPUPlacement: Bool

    var compilationDescriptor: MPSGraphCompilationDescriptor? {
        guard useGPUPlacement else { return nil }
        let descriptor = MPSGraphCompilationDescriptor()
        descriptor.optimizationLevel = .level0
        return descriptor
    }

    public init(preferredDevice: MTLDevice? = nil) throws {
        let device: MTLDevice
        if let preferred = preferredDevice {
            device = preferred
        } else if let system = MTLCreateSystemDefaultDevice() {
            device = system
        } else {
            throw InferenceContextError.noMetalDevice
        }
        guard let queue = device.makeCommandQueue() else {
            throw InferenceContextError.commandQueueCreationFailed
        }
        self.useGPUPlacement = device.hasUnifiedMemory && device.supportsFamily(.apple7)
            && ProcessInfo.processInfo.environment["RIFE_REFERENCE"] != "1"
        self.device = device
        self.commandQueue = queue
        self.graph = MPSGraph()
        self.warpKernel = try BackwardWarpKernel(device: device)
        self.conversionKernels = try ConversionKernels(device: device)
        self.mpsGraphDevice = MPSGraphDevice(mtlDevice: device)
    }
}

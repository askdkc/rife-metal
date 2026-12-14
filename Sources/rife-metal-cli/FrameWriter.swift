import AVFoundation
import RifeMetal

/// One producer, one ordered writer. A slot covers both queued work and the
/// frame currently being encoded. The producer waits before adding a third.
final class FrameWriter {
    private let queue = DispatchQueue(label: "rife.output")
    private let slots = DispatchSemaphore(value: 2)
    private let lock = NSLock()
    private var failure: Error?

    private func check() throws {
        lock.lock()
        defer { lock.unlock() }
        if let failure { throw failure }
    }

    func enqueue(_ job: @escaping () throws -> Void) throws {
        slots.wait()
        do { try check() } catch {
            slots.signal()
            throw error
        }
        queue.async {
            defer { self.slots.signal() }
            do {
                try self.check()
                try autoreleasepool(invoking: job)
            } catch {
                self.lock.lock()
                self.failure = error
                self.lock.unlock()
            }
        }
    }

    func drain() throws {
        queue.sync {}
        try check()
    }
}

/// Write sRGB BGRA surfaces directly to a ProRes 4444 QuickTime track.
/// Append and finish are serialized by FrameWriter.
final class MovieWriter {
    private let writer: AVAssetWriter
    private let input: AVAssetWriterInput
    private let adaptor: AVAssetWriterInputPixelBufferAdaptor
    private let fps: Double
    private var last = CMTime.invalid

    init(url: URL, width: Int, height: Int, fps: Double) throws {
        self.fps = fps
        writer = try AVAssetWriter(outputURL: url, fileType: .mov)
        let settings: [String: Any] = [
            AVVideoCodecKey: AVVideoCodecType.proRes4444,
            AVVideoWidthKey: width, AVVideoHeightKey: height,
            AVVideoColorPropertiesKey: [
                AVVideoColorPrimariesKey: AVVideoColorPrimaries_ITU_R_709_2,
                AVVideoTransferFunctionKey: kCVImageBufferTransferFunction_sRGB as String,
                AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_709_2
            ]
        ]
        input = AVAssetWriterInput(mediaType: .video, outputSettings: settings)
        input.mediaTimeScale = 600_000
        adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: nil)
        guard writer.canAdd(input) else { throw RifeError.inferenceFailed("Unsupported video settings") }
        writer.add(input)
        guard writer.startWriting() else { throw writer.error ?? RifeError.inferenceFailed("Cannot start video") }
        writer.startSession(atSourceTime: .zero)
    }

    func append(_ frame: CVPixelBuffer, position: Double) throws {
        let pts = CMTime(seconds: position / fps, preferredTimescale: input.mediaTimeScale)
        guard pts.isNumeric, !last.isValid || pts > last else {
            throw RifeError.invalidTimesteps("Video timestamps overlap")
        }
        let deadline = DispatchTime.now() + .seconds(60)
        while !input.isReadyForMoreMediaData {
            guard writer.status == .writing, DispatchTime.now() < deadline else {
                throw writer.error ?? RifeError.inferenceFailed("Video writer stalled")
            }
            Thread.sleep(forTimeInterval: 0.002)
        }
        guard adaptor.append(frame, withPresentationTime: pts) else {
            throw writer.error ?? RifeError.inferenceFailed("Video append failed")
        }
        last = pts
    }

    func finish() throws {
        input.markAsFinished()
        let done = DispatchSemaphore(value: 0)
        writer.finishWriting { done.signal() }
        done.wait()
        guard writer.status == .completed else {
            throw writer.error ?? RifeError.inferenceFailed("Video finalization failed")
        }
    }

    func cancel() {
        if writer.status == .writing { writer.cancelWriting() }
    }
}

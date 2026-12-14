import XCTest
import CoreVideo
@testable import RifeMetal

final class AnimeRegressionTests: XCTestCase {
    // Cel shading, high-contrast outlines, a one-pixel highlight and clipped edges.
    private let width = 253, height = 143
    private func cel(_ offset: Int, surface: Bool = true) throws -> CVPixelBuffer {
        var p: CVPixelBuffer?
        let attrs = surface ? [kCVPixelBufferIOSurfacePropertiesKey: [:] as NSDictionary] as CFDictionary : nil
        let format = kCVPixelFormatType_32BGRA
        CVPixelBufferCreate(nil, width, height, format, attrs, &p)
        let buffer = try XCTUnwrap(p)
        CVPixelBufferLockBaseAddress(buffer, [])
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
        for y in 0..<height {
            let row = CVPixelBufferGetBaseAddress(buffer)!.advanced(by: y * CVPixelBufferGetBytesPerRow(buffer))
            for x in 0..<width {
                let dx = x - 118 - offset, dy = y - 70
                let r = dx * dx + dy * dy
                var c: UInt32 = y == height-1 || x == width-1 ? 0xff313147 : 0xffa3d9ef
                if r < 3600 { c = r >= 3249 ? 0xff191834 : (dy > dx ? 0xffca5359 : 0xffff9973) }
                if abs(dx) == 18 && abs(dy) < 12 { c = 0xff191834 }
                if dy == -29 && abs(dx) < 24 { c = 0xffffffff }
                row.storeBytes(of: c, toByteOffset: 4*x, as: UInt32.self)
            }
        }
        return buffer
    }

    private func pixels(_ p: CVPixelBuffer) -> [UInt32] {
        CVPixelBufferLockBaseAddress(p, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(p, .readOnly) }
        var result = [UInt32]()
        for y in 0..<height {
            let ptr = CVPixelBufferGetBaseAddress(p)!.advanced(by: y * CVPixelBufferGetBytesPerRow(p))
            result += UnsafeBufferPointer(start: ptr.assumingMemoryBound(to: UInt32.self), count: width)
        }
        return result
    }

    func testChannelOrderAndNonSurfaceFallback() throws {
        let engine = try RifeInterpolator(configuration: .bundled())
        let a = try cel(0), b = try cel(5)
        let expected = try pixels(engine.interpolate(previous: a, current: b))
        let result = try engine.interpolate(previous: a, current: cel(5, surface: false))
        XCTAssertTrue(pixels(result) == expected)
        XCTAssertEqual(expected[0], 0xffa3d9ef)
        var out: CVPixelBuffer?
        CVPixelBufferCreate(nil, 256, 128, kCVPixelFormatType_32BGRA, nil, &out)
        let plain = try XCTUnwrap(out)
        let input = try makeBGRABuffer(width: 256, height: 128, fillByte: 117)
        try engine.interpolate(previous: input, current: input, output: plain)
        CVPixelBufferLockBaseAddress(plain, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(plain, .readOnly) }
        XCTAssertEqual(CVPixelBufferGetBaseAddress(plain)!.load(as: UInt32.self), 0xff757575)
    }

    // An independent, explicitly edge-extended source. Optical flow may
    // legitimately move the last pixel, especially on the coarse grid.
    private func padded(_ frame: CVPixelBuffer, multiple: Int) throws -> CVPixelBuffer {
        let w = (width + multiple - 1) / multiple * multiple
        let h = (height + multiple - 1) / multiple * multiple
        let result = try makeBGRABuffer(width: w, height: h)
        let original = pixels(frame)
        CVPixelBufferLockBaseAddress(result, [])
        defer { CVPixelBufferUnlockBaseAddress(result, []) }
        let base = CVPixelBufferGetBaseAddress(result)!
        for y in 0..<h {
            let row = base.advanced(by: y * CVPixelBufferGetBytesPerRow(result))
            for x in 0..<w {
                let pixel = original[min(y, height-1)*width + min(x, width-1)]
                row.storeBytes(of: pixel, toByteOffset: x*4, as: UInt32.self)
            }
        }
        return result
    }

    func testCelMotionEdgesAndOrderAcrossTiers() throws {
        let a = try cel(0), b = try cel(12)
        for tier in RifeQualityTier.allCases {
            let engine = try RifeInterpolator(configuration: .bundled(qualityTier: tier))
            let stream = try engine.makeStream(width: width, height: height)
            let times: [Float] = [0.75, 0.25, 0.5, 0.25]
            _ = try stream.push(a)
            let outputs = try stream.push(b, timesteps: times)
            XCTAssertEqual(outputs.count, times.count)
            let snapshot = outputs.map(pixels)
            XCTAssertTrue(snapshot[1] == snapshot[3])
            let full = try engine.interpolate(previous: padded(a, multiple: tier.paddingMultiple),
                                              current: padded(b, multiple: tier.paddingMultiple),
                                              timesteps: times)
            for (i, frame) in snapshot.enumerated() {
                let t = times[i]
                let single = try engine.interpolate(previous: a, current: b, timesteps: [t])
                XCTAssertTrue(pixels(single[0]) == frame, "Wrong output for \(tier) at \(t)")
                XCTAssertEqual(frame[0], 0xffa3d9ef)
                XCTAssertTrue(pixels(full[i]) == frame, "Padded edges changed for \(tier) at \(t)")
            }
            // A retained output must not be recycled by later pushes.
            for i in 0..<6 { _ = try stream.push(i.isMultiple(of: 2) ? a : b) }
            XCTAssertTrue(snapshot == outputs.map(pixels))
            if tier == .hq {
                // Track the dark left outline on the center scanline.
                let positions = try [1, 2, 0].map { index in
                    try XCTUnwrap((40..<90).first { (snapshot[index][70 * width + $0] & 255) < 130 })
                }
                for (position, expected) in zip(positions, [62, 65, 68]) {
                    XCTAssertLessThanOrEqual(abs(position - expected), 2)
                }
                XCTAssertTrue(positions[0] < positions[1] && positions[1] < positions[2])
            }
        }
    }

    func testConsumerFailureDoesNotAdvanceCachedFrame() throws {
        enum Stop: Error { case requested }
        let engine = try RifeInterpolator(configuration: .bundled())
        let stream = try engine.makeStream(width: width, height: height)
        let a = try cel(0), b = try cel(6), c = try cel(12)
        _ = try stream.push(a)
        var indices: [Int] = []
        XCTAssertThrowsError(try stream.push(b, timesteps: [0.25, 0.5, 0.75]) { i, _ in
            indices.append(i)
            if i == 1 { throw Stop.requested }
        })
        XCTAssertEqual(indices, [0, 1])
        let actual = try XCTUnwrap(stream.push(c))
        let expected = try engine.interpolate(previous: a, current: c)
        XCTAssertTrue(pixels(actual) == pixels(expected))
    }

    func testStaticLineArtDoesNotFlicker() throws {
        let image = try cel(0)
        let original = pixels(image)
        let engine = try RifeInterpolator(configuration: .bundled())
        let stream = try engine.makeStream(width: width, height: height)
        _ = try stream.push(image)
        let first = try XCTUnwrap(stream.push(image))
        let expected = pixels(first)
        let error = zip(original, expected).reduce(0) { sum, pair in
            sum + abs(Int(pair.0 & 255) - Int(pair.1 & 255))
        }
        XCTAssertLessThan(Double(error) / Double(width*height), 1.0)
        for _ in 0..<10 {
            let next = try XCTUnwrap(stream.push(image))
            XCTAssertTrue(pixels(next) == expected)
        }
    }
}

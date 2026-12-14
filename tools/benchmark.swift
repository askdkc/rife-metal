import CoreVideo
import Foundation
import Metal
import RifeMetal
import RifeMetalCore

// Build and launch via tools/benchmark.py. Each invocation is one fresh process.
let args = CommandLine.arguments
precondition(args.count == 6, "expected width height tier iterations single|multi|stream")
let w = Int(args[1])!
let h = Int(args[2])!
let tier = RifeQualityTier(rawValue: args[3])!
let count = Int(args[4])!
let mode = args[5]
precondition(["single", "multi", "stream"].contains(mode))
let device = MTLCreateSystemDefaultDevice()!
func image(_ shift: Int) throws -> CVPixelBuffer {
  let pb = try PixelBufferConvert.makeOutputPixelBuffer(width: w, height: h)
  CVPixelBufferLockBaseAddress(pb, [])
  defer { CVPixelBufferUnlockBaseAddress(pb, []) }
  for y in 0..<h {
    let p = CVPixelBufferGetBaseAddress(pb)!.advanced(by: y * CVPixelBufferGetBytesPerRow(pb))
      .assumingMemoryBound(to: UInt32.self)
    for x in 0..<w {
      let r = (x + shift + y / 3) % 161
      p[x] = r < 3 ? 0xff14_1722 : (r < 80 ? 0xffe3_9c74 : 0xff67_8faf)
    }
  }
  return pb
}
let a = try image(0)
let b = try image(7)
func usage() -> rusage_info_v4 {
  var r = rusage_info_v4()
  withUnsafeMutablePointer(to: &r) {
    $0.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) {
      precondition(proc_pid_rusage(getpid(), RUSAGE_INFO_V4, $0) == 0)
    }
  }
  return r
}
func swap() -> UInt64 {
  var s = xsw_usage()
  var n = MemoryLayout<xsw_usage>.size
  precondition(sysctlbyname("vm.swapusage", &s, &n, nil, 0) == 0)
  return s.xsu_used
}
var peak = 0
let sampleQueue = DispatchQueue(label: "rife.profile")
let sampler = DispatchSource.makeTimerSource(queue: sampleQueue)
if ProcessInfo.processInfo.environment["RIFE_VERBOSE"] == "1" {
  sampler.schedule(deadline: .now(), repeating: .milliseconds(2))
  sampler.setEventHandler { peak = max(peak, device.currentAllocatedSize) }
  sampler.resume()
}
var engine: RifeInterpolator?
var stream: RifeStream?
do {
  let times: [Float] = mode == "multi" ? [0.25, 0.5, 0.75] : [0.5]
  for i in 0...count {
    try autoreleasepool {
      let before = swap()
      let start = usage()
      let t = DispatchTime.now().uptimeNanoseconds
      if engine == nil {
        engine = try RifeInterpolator(
          configuration: .bundled(qualityTier: tier, preferredDevice: device))
      }
      let outputs: [CVPixelBuffer]
      if mode == "stream" {
        if stream == nil {
          stream = try engine!.makeStream(width: w, height: h)
          _ = try stream!.push(a, timesteps: [])
        }
        outputs = try stream!.push(i.isMultiple(of: 2) ? b : a, timesteps: times)
      } else {
        outputs = try engine!.interpolate(previous: a, current: b, timesteps: times)
      }
      let elapsed = DispatchTime.now().uptimeNanoseconds - t
      let end = usage()
      precondition(outputs.count == times.count)
      var signature = 0
      for pb in outputs {
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        let base = CVPixelBufferGetBaseAddress(pb)!
        for y in stride(from: 0, to: h, by: 79) {
          for x in stride(from: 0, to: w, by: 31) {
            let color = base.load(
              fromByteOffset: y * CVPixelBufferGetBytesPerRow(pb) + x * 4, as: UInt32.self)
            precondition(color >> 24 == 255)
            signature = signature &* 31 &+ Int(color)
          }
        }
      }
      var tb = mach_timebase_info_data_t()
      mach_timebase_info(&tb)
      let ticks = end.ri_user_time + end.ri_system_time - start.ri_user_time - start.ri_system_time
      let cpu = ticks * UInt64(tb.numer) / UInt64(tb.denom)
      print(
        "\(tier.rawValue),\(h),\(mode),\(i),\(outputs.count),\(elapsed),\(cpu),\(before),\(end.ri_phys_footprint),\(end.ri_lifetime_max_phys_footprint),\(device.currentAllocatedSize),\(swap()),\(signature)"
      )
      fflush(stdout)
    }
  }
}
if ProcessInfo.processInfo.environment["RIFE_VERBOSE"] == "1" {
  sampler.cancel()
  sampleQueue.sync {}
  FileHandle.standardError.write(Data("sampled_peak=\(peak)\n".utf8))
}

# SIMD-Accelerated Softmax

High-performance softmax implementation using AVX SIMD instructions for Go.

## Performance

Performance benchmarks on Intel Xeon @ 2.60GHz (see [benchmarks.csv](benchmarks/benichmarks.csv) and [benchmarks.html](benchmarks/benchmarks.html) for detailed results):

| Array Size | Standard | Partial SIMD | Full SIMD |
|------------|----------|--------------|-----------|
| 64         | 733 ns   | 342 ns (2.1x) | 192 ns (3.8x) |
| 256        | 2,827 ns | 1,412 ns (2.0x) | 793 ns (3.6x) |
| 1,024      | 11,163 ns | 5,662 ns (2.0x) | 3,204 ns (3.5x) |
| 4,096      | 44,482 ns | 22,468 ns (2.0x) | 12,761 ns (3.5x) |

All implementations use zero heap allocations.

## Features

- [x] Numerically stable (max subtraction)
- [x] SIMD-accelerated exponential computation (AVX)
- [x] Optional full SIMD vectorization
- [x] Zero allocations
- [x] Comprehensive test coverage

## Requirements

- Go 1.21 or later
- x86-64 CPU with AVX support (Intel Haswell 2013+, AMD Excavator 2015+)

Check CPU support:
```bash
# Linux
grep avx /proc/cpuinfo

# macOS
sysctl machdep.cpu.features | grep AVX
```

## Installation

```bash
go get github.com/ha1tch/go-simd-softmax
```

## Usage

```go
package main

import "github.com/ha1tch/go-simd-softmax"

func main() {
    input := []float64{1.0, 2.0, 3.0, 4.0, 5.0}
    output := make([]float64, len(input))
    
    // Partial SIMD (2x faster than standard)
    softmax.Softmax(input, output)
    
    // Full SIMD (3.5x faster than standard)
    softmax.SoftmaxFullSIMD(input, output)
}
```

## API

### `func Softmax(input, output []float64)`

Computes softmax with SIMD-accelerated exponential computation. Achieves approximately 2x speedup over standard implementation.

**Panics** if `len(input) != len(output)` or if either slice is empty.

### `func SoftmaxFullSIMD(input, output []float64)`

Fully vectorized softmax implementation. Vectorizes all operations: max finding, subtraction, exp, sum, and division. Achieves approximately 3.5x speedup over standard implementation.

**Panics** if `len(input) != len(output)` or if either slice is empty.

### `func SoftmaxStandard(input, output []float64)`

Baseline implementation using `math.Exp`. Provided for benchmarking comparison.

## Benchmark Conditions

The performance results shown above were obtained under the following conditions:

- **CPU**: Intel Xeon @ 2.60GHz
- **OS**: Linux amd64
- **Go**: 1.21+
- **Benchmark command**: `go test -bench=. -benchmem -benchtime=5s`
- **Data**: Sequential float64 arrays initialized with `float64(i) / 100.0`
- **Memory**: Pre-allocated output slices (zero allocations during benchmark)

Performance may vary based on:
- CPU architecture and clock speed
- Memory bandwidth and cache configuration
- Array size and data access patterns
- CPU temperature and throttling
- System load and background processes

For production use, benchmark on your target hardware with representative workloads.

## Implementation Details

### Partial SIMD
- Vectorizes exponential computation (4-way parallel, AVX)
- Scalar operations for max, subtraction, sum, division
- Achieves 2x speedup

### Full SIMD
- Vectorizes all operations using AVX instructions
- 4-way parallel processing with horizontal reductions
- Achieves 3.5x speedup
- Slightly larger relative error (~1e-4 vs 1e-8) due to different accumulation order

### Numerical Stability
Both implementations use max subtraction for numerical stability:
```
softmax(x_i) = exp(x_i - max(x)) / sum(exp(x_j - max(x)))
```

This prevents overflow for large input values.

## Testing

```bash
# Run all tests
go test -v

# Run benchmarks
go test -bench=. -benchmem

# Run specific size benchmark
go test -bench=BenchmarkSoftmax/Full/n=1024
```

## License

[Specify your license]

## Contributing

Contributions welcome. Please ensure:
- All tests pass
- Code is formatted with `gofmt`
- Benchmarks show no performance regression
- Documentation is updated

## Acknowledgments

Exponential implementation based on range reduction and polynomial approximation techniques.

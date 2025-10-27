package softmax

import "math"

// Softmax computes the softmax function with numerical stability.
// Uses max subtraction: output[i] = exp(input[i] - max) / sum(exp(input - max))
// Exponential computation is SIMD-accelerated (AVX).
//
// Panics if len(input) != len(output) or if either slice is empty.
func Softmax(input, output []float64) {
	if len(input) == 0 {
		panic("softmax: empty input slice")
	}
	if len(input) != len(output) {
		panic("softmax: input and output must have the same length")
	}

	max := input[0]
	for _, v := range input[1:] {
		if v > max {
			max = v
		}
	}

	for i, v := range input {
		output[i] = v - max
	}

	ExpSlice(output, output)

	sum := 0.0
	for _, v := range output {
		sum += v
	}

	for i := range output {
		output[i] /= sum
	}
}

// SoftmaxFullSIMD is a fully vectorized softmax implementation.
// Vectorizes all operations: max finding, subtraction, exp, sum, and division.
//
// Panics if len(input) != len(output) or if either slice is empty.
func SoftmaxFullSIMD(input, output []float64)

// SoftmaxStandard is a baseline implementation using math.Exp.
// Provided for benchmarking comparison.
func SoftmaxStandard(input, output []float64) {
	if len(input) == 0 {
		panic("softmax: empty input slice")
	}
	if len(input) != len(output) {
		panic("softmax: input and output must have the same length")
	}

	max := input[0]
	for _, v := range input[1:] {
		if v > max {
			max = v
		}
	}

	sum := 0.0
	for i, v := range input {
		output[i] = math.Exp(v - max)
		sum += output[i]
	}

	for i := range output {
		output[i] /= sum
	}
}

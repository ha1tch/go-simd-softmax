package main

import (
	"fmt"
	"softmax"
	"time"
)

func main() {
	// Example: Classification scores
	logits := []float64{2.0, 1.0, 0.1, 3.0}
	probs := make([]float64, len(logits))

	softmax.Softmax(logits, probs)

	fmt.Println("Classification Example")
	fmt.Printf("Logits:        %v\n", logits)
	fmt.Printf("Probabilities: ")
	for i, p := range probs {
		if i > 0 {
			fmt.Print(", ")
		}
		fmt.Printf("%.4f", p)
	}
	fmt.Println()

	// Performance comparison
	const size = 1024
	input := make([]float64, size)
	for i := range input {
		input[i] = float64(i) / 100.0
	}

	output := make([]float64, size)
	iterations := 10000

	// Partial SIMD
	start := time.Now()
	for i := 0; i < iterations; i++ {
		softmax.Softmax(input, output)
	}
	partialTime := time.Since(start)

	// Full SIMD
	start = time.Now()
	for i := 0; i < iterations; i++ {
		softmax.SoftmaxFullSIMD(input, output)
	}
	fullTime := time.Since(start)

	// Standard
	start = time.Now()
	for i := 0; i < iterations; i++ {
		softmax.SoftmaxStandard(input, output)
	}
	stdTime := time.Since(start)

	fmt.Printf("\nPerformance (n=%d, %d iterations):\n", size, iterations)
	fmt.Printf("  Standard:     %v (%.0f ns/op)\n", stdTime, float64(stdTime.Nanoseconds())/float64(iterations))
	fmt.Printf("  Partial SIMD: %v (%.0f ns/op, %.2fx faster)\n", partialTime, float64(partialTime.Nanoseconds())/float64(iterations), float64(stdTime)/float64(partialTime))
	fmt.Printf("  Full SIMD:    %v (%.0f ns/op, %.2fx faster)\n", fullTime, float64(fullTime.Nanoseconds())/float64(iterations), float64(stdTime)/float64(fullTime))
}

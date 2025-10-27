package softmax

import (
	"fmt"
	"math"
	"testing"
)

func TestSoftmax(t *testing.T) {
	tests := []struct {
		name  string
		input []float64
		want  []float64
		eps   float64
	}{
		{
			name:  "uniform",
			input: []float64{5.0, 5.0, 5.0, 5.0},
			want:  []float64{0.25, 0.25, 0.25, 0.25},
			eps:   1e-6,
		},
		{
			name:  "single",
			input: []float64{42.0},
			want:  []float64{1.0},
			eps:   1e-6,
		},
		{
			name:  "small",
			input: []float64{1.0, 2.0, 3.0},
			eps:   1e-6,
		},
		{
			name:  "large_values",
			input: []float64{1000.0, 1001.0, 1002.0},
			eps:   1e-6,
		},
		{
			name:  "negative",
			input: []float64{-1.0, -2.0, -3.0},
			eps:   1e-6,
		},
		{
			name:  "simd_aligned",
			input: []float64{1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0},
			eps:   1e-6,
		},
		{
			name:  "remainder_2",
			input: []float64{0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0},
			eps:   1e-6,
		},
		{
			name:  "large",
			input: make([]float64, 100),
			eps:   1e-6,
		},
	}

	for i := range tests[len(tests)-1].input {
		tests[len(tests)-1].input[i] = float64(i) / 10.0
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			output := make([]float64, len(tt.input))
			Softmax(tt.input, output)

			sum := 0.0
			for _, v := range output {
				sum += v
			}
			if math.Abs(sum-1.0) > tt.eps {
				t.Errorf("sum = %v, want 1.0 (±%v)", sum, tt.eps)
			}

			for i, v := range output {
				if v < 0 {
					t.Errorf("output[%d] = %v, want non-negative", i, v)
				}
			}

			if tt.want != nil {
				for i, want := range tt.want {
					if math.Abs(output[i]-want) > tt.eps {
						t.Errorf("output[%d] = %v, want %v (±%v)", i, output[i], want, tt.eps)
					}
				}
			}
		})
	}
}

func TestSoftmaxPanics(t *testing.T) {
	t.Run("empty", func(t *testing.T) {
		defer func() {
			if r := recover(); r == nil {
				t.Errorf("expected panic for empty input")
			}
		}()
		Softmax([]float64{}, []float64{})
	})

	t.Run("mismatched", func(t *testing.T) {
		defer func() {
			if r := recover(); r == nil {
				t.Errorf("expected panic for mismatched lengths")
			}
		}()
		input := []float64{1, 2, 3}
		output := []float64{0, 0}
		Softmax(input, output)
	})
}

func TestSoftmaxVsStandard(t *testing.T) {
	sizes := []int{1, 4, 8, 10, 15, 64, 100, 1000}

	for _, size := range sizes {
		t.Run(fmt.Sprintf("size=%d", size), func(t *testing.T) {
			input := make([]float64, size)
			for i := range input {
				input[i] = float64(i)/10.0 - 5.0
			}

			outputSIMD := make([]float64, size)
			outputStd := make([]float64, size)

			Softmax(input, outputSIMD)
			SoftmaxStandard(input, outputStd)

			for i := range outputSIMD {
				diff := math.Abs(outputSIMD[i] - outputStd[i])
				relErr := diff / math.Abs(outputStd[i])
				if relErr > 1e-8 {
					t.Errorf("index %d: SIMD=%v, Standard=%v, relErr=%e",
						i, outputSIMD[i], outputStd[i], relErr)
				}
			}
		})
	}
}

func TestSoftmaxFullSIMD(t *testing.T) {
	sizes := []int{1, 4, 8, 10, 15, 64, 100, 1000}

	for _, size := range sizes {
		t.Run(fmt.Sprintf("size=%d", size), func(t *testing.T) {
			input := make([]float64, size)
			for i := range input {
				input[i] = float64(i)/10.0 - 5.0
			}

			outputFull := make([]float64, size)
			outputStd := make([]float64, size)

			SoftmaxFullSIMD(input, outputFull)
			SoftmaxStandard(input, outputStd)

			for i := range outputFull {
				diff := math.Abs(outputFull[i] - outputStd[i])
				relErr := diff / math.Abs(outputStd[i])
				if relErr > 1e-4 {
					t.Errorf("index %d: FullSIMD=%v, Standard=%v, relErr=%e",
						i, outputFull[i], outputStd[i], relErr)
				}
			}

			sum := 0.0
			for _, v := range outputFull {
				sum += v
			}
			if math.Abs(sum-1.0) > 1e-6 {
				t.Errorf("sum = %v, want 1.0", sum)
			}
		})
	}
}

func BenchmarkSoftmax(b *testing.B) {
	sizes := []int{64, 256, 1024, 4096}

	for _, size := range sizes {
		input := make([]float64, size)
		for i := range input {
			input[i] = float64(i) / 100.0
		}

		b.Run(fmt.Sprintf("Partial/n=%d", size), func(b *testing.B) {
			output := make([]float64, size)
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				Softmax(input, output)
			}
		})

		b.Run(fmt.Sprintf("Full/n=%d", size), func(b *testing.B) {
			output := make([]float64, size)
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				SoftmaxFullSIMD(input, output)
			}
		})

		b.Run(fmt.Sprintf("Standard/n=%d", size), func(b *testing.B) {
			output := make([]float64, size)
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				SoftmaxStandard(input, output)
			}
		})
	}
}

package softmax

// ExpVec4 computes exponential for 4 float64 values simultaneously using AVX2.
func ExpVec4(dst, src *[4]float64)

// ExpSlice computes exponential for a slice using AVX2 vectorization.
// Processes 4 values at a time, with scalar fallback for remainder.
func ExpSlice(dst, src []float64)

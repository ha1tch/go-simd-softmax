package softmax

// Exp computes e^x using optimized assembly implementation.
// Uses range reduction and polynomial approximation for speed.
func Exp(x float64) float64

// Fast exponential function implementation in x86-64 assembly
// func Exp(x float64) float64

#include "textflag.h"

// Constants stored as global data
DATA exp_log2e<>+0x00(SB)/8, $0x3FF71547652B82FE  // log2(e) = 1.4426950408889634
DATA exp_ln2hi<>+0x00(SB)/8, $0x3FE62E42FEE00000  // ln(2) high bits
DATA exp_ln2lo<>+0x00(SB)/8, $0x3DEA39EF35793C76  // ln(2) low bits
DATA exp_one<>+0x00(SB)/8, $0x3FF0000000000000    // 1.0
DATA exp_half<>+0x00(SB)/8, $0x3FE0000000000000   // 0.5
DATA exp_max<>+0x00(SB)/8, $0x40862E42FEFA39EF    // ~709.78
DATA exp_min<>+0x00(SB)/8, $0xC0874910D52D3052    // ~-745.13
DATA exp_inf<>+0x00(SB)/8, $0x7FF0000000000000    // +Inf

// Polynomial coefficients for exp(r) where r is small
// exp(r) = 1 + r + r²/2! + r³/3! + r⁴/4! + r⁵/5! + r⁶/6! + r⁷/7!
DATA exp_p1<>+0x00(SB)/8, $0x3FF0000000000000     // 1/1! = 1
DATA exp_p2<>+0x00(SB)/8, $0x3FE0000000000000     // 1/2! = 0.5
DATA exp_p3<>+0x00(SB)/8, $0x3FC5555555555555     // 1/3! = 0.166666...
DATA exp_p4<>+0x00(SB)/8, $0x3FA5555555555555     // 1/4! = 0.041666...
DATA exp_p5<>+0x00(SB)/8, $0x3F81111111111111     // 1/5! = 0.008333...
DATA exp_p6<>+0x00(SB)/8, $0x3F56C16C16C16C17     // 1/6! = 0.001388...
DATA exp_p7<>+0x00(SB)/8, $0x3F2A01A01A01A01A     // 1/7! = 0.000198...

GLOBL exp_log2e<>(SB), RODATA, $8
GLOBL exp_ln2hi<>(SB), RODATA, $8
GLOBL exp_ln2lo<>(SB), RODATA, $8
GLOBL exp_one<>(SB), RODATA, $8
GLOBL exp_half<>(SB), RODATA, $8
GLOBL exp_max<>(SB), RODATA, $8
GLOBL exp_min<>(SB), RODATA, $8
GLOBL exp_inf<>(SB), RODATA, $8
GLOBL exp_p1<>(SB), RODATA, $8
GLOBL exp_p2<>(SB), RODATA, $8
GLOBL exp_p3<>(SB), RODATA, $8
GLOBL exp_p4<>(SB), RODATA, $8
GLOBL exp_p5<>(SB), RODATA, $8
GLOBL exp_p6<>(SB), RODATA, $8
GLOBL exp_p7<>(SB), RODATA, $8

// func Exp(x float64) float64
TEXT ·Exp(SB), NOSPLIT, $0-16
    // Load input x
    MOVSD x+0(FP), X0
    
    // Check for overflow
    MOVSD exp_max<>(SB), X1
    UCOMISD X0, X1
    JBE overflow
    
    // Check for underflow
    MOVSD exp_min<>(SB), X1
    UCOMISD X1, X0
    JBE underflow
    
    // Compute n = round(x * log2(e))
    MOVSD exp_log2e<>(SB), X1
    MULSD X0, X1             // X1 = x * log2(e)
    
    // Round to nearest integer using floor(x + 0.5) for positive, ceil(x - 0.5) for negative
    // Simpler approach: use CVTTSD2SL which truncates towards zero, after adding appropriate offset
    MOVSD exp_half<>(SB), X2
    MOVSD X1, X3
    XORPD X4, X4             // Zero
    UCOMISD X1, X4           // Compare 0 with X1
    JA negative_round        // If X1 < 0, jump to negative handling
    
    ADDSD X2, X1             // X1 + 0.5 for positive
    CVTTSD2SL X1, AX         // Truncate to get round
    JMP round_done
    
negative_round:
    SUBSD X2, X1             // X1 - 0.5 for negative
    CVTTSD2SL X1, AX         // Truncate to get round
    
round_done:
    CVTSL2SD AX, X2          // Convert n back to double
    
    // Compute r = x - n*ln(2) using compensated summation
    MOVSD exp_ln2hi<>(SB), X3
    MOVSD X2, X4
    MULSD X3, X4             // n * ln(2)_hi
    MOVSD X0, X5
    SUBSD X4, X5             // r_hi = x - n*ln(2)_hi
    
    MOVSD exp_ln2lo<>(SB), X3
    MULSD X2, X3             // n * ln(2)_lo
    SUBSD X3, X5             // r = x - n*ln(2) (high precision)
    
    // Compute exp(r) using Taylor series
    // exp(r) = 1 + r*(1 + r/2*(1 + r/3*(1 + r/4*(1 + r/5*(1 + r/6*(1 + r/7))))))
    MOVSD X5, X6             // X6 = r
    
    // Horner's method: start from innermost
    MOVSD exp_p7<>(SB), X7   // 1/7!
    MULSD X6, X7             // r/7!
    MOVSD exp_p6<>(SB), X8
    ADDSD X8, X7             // 1/6! + r/7!
    MULSD X6, X7             // r*(1/6! + r/7!)
    MOVSD exp_p5<>(SB), X8
    ADDSD X8, X7             // 1/5! + r*(1/6! + r/7!)
    MULSD X6, X7             // r*(1/5! + r*(1/6! + r/7!))
    MOVSD exp_p4<>(SB), X8
    ADDSD X8, X7             // 1/4! + r*(...)
    MULSD X6, X7             // r*(1/4! + r*(...))
    MOVSD exp_p3<>(SB), X8
    ADDSD X8, X7             // 1/3! + r*(...)
    MULSD X6, X7             // r*(1/3! + r*(...))
    MOVSD exp_p2<>(SB), X8
    ADDSD X8, X7             // 1/2! + r*(...)
    MULSD X6, X7             // r*(1/2! + r*(...))
    MOVSD exp_p1<>(SB), X8
    ADDSD X8, X7             // 1 + r*(1/2! + r*(...))
    MULSD X6, X7             // r*(1 + r*(1/2! + r*(...)))
    MOVSD exp_one<>(SB), X8
    ADDSD X8, X7             // 1 + r + r²/2! + ... = exp(r)
    
    // Scale by 2^n
    MOVL $1023, BX
    ADDL BX, AX              // n + bias
    SHLQ $52, AX             // Shift to exponent position
    MOVQ AX, X8
    MULSD X8, X7             // exp(r) * 2^n
    
    MOVSD X7, ret+8(FP)
    RET

overflow:
    MOVSD exp_inf<>(SB), X0
    MOVSD X0, ret+8(FP)
    RET

underflow:
    XORPD X0, X0
    MOVSD X0, ret+8(FP)
    RET

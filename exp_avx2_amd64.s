// Fast SIMD exponential function implementation using AVX
// Processes 4 float64 values simultaneously
// Uses only instructions supported by Go assembler

#include "textflag.h"

// Constants for AVX (broadcast to all 4 lanes)
// Each constant is replicated 4 times for SIMD lanes
DATA simd_log2e<>+0x00(SB)/8, $0x3FF71547652B82FE
DATA simd_log2e<>+0x08(SB)/8, $0x3FF71547652B82FE
DATA simd_log2e<>+0x10(SB)/8, $0x3FF71547652B82FE
DATA simd_log2e<>+0x18(SB)/8, $0x3FF71547652B82FE

DATA simd_ln2hi<>+0x00(SB)/8, $0x3FE62E42FEE00000
DATA simd_ln2hi<>+0x08(SB)/8, $0x3FE62E42FEE00000
DATA simd_ln2hi<>+0x10(SB)/8, $0x3FE62E42FEE00000
DATA simd_ln2hi<>+0x18(SB)/8, $0x3FE62E42FEE00000

DATA simd_ln2lo<>+0x00(SB)/8, $0x3DEA39EF35793C76
DATA simd_ln2lo<>+0x08(SB)/8, $0x3DEA39EF35793C76
DATA simd_ln2lo<>+0x10(SB)/8, $0x3DEA39EF35793C76
DATA simd_ln2lo<>+0x18(SB)/8, $0x3DEA39EF35793C76

DATA simd_one<>+0x00(SB)/8, $0x3FF0000000000000
DATA simd_one<>+0x08(SB)/8, $0x3FF0000000000000
DATA simd_one<>+0x10(SB)/8, $0x3FF0000000000000
DATA simd_one<>+0x18(SB)/8, $0x3FF0000000000000

DATA simd_half<>+0x00(SB)/8, $0x3FE0000000000000
DATA simd_half<>+0x08(SB)/8, $0x3FE0000000000000
DATA simd_half<>+0x10(SB)/8, $0x3FE0000000000000
DATA simd_half<>+0x18(SB)/8, $0x3FE0000000000000

// Polynomial coefficients
DATA simd_p2<>+0x00(SB)/8, $0x3FE0000000000000
DATA simd_p2<>+0x08(SB)/8, $0x3FE0000000000000
DATA simd_p2<>+0x10(SB)/8, $0x3FE0000000000000
DATA simd_p2<>+0x18(SB)/8, $0x3FE0000000000000

DATA simd_p3<>+0x00(SB)/8, $0x3FC5555555555555
DATA simd_p3<>+0x08(SB)/8, $0x3FC5555555555555
DATA simd_p3<>+0x10(SB)/8, $0x3FC5555555555555
DATA simd_p3<>+0x18(SB)/8, $0x3FC5555555555555

DATA simd_p4<>+0x00(SB)/8, $0x3FA5555555555555
DATA simd_p4<>+0x08(SB)/8, $0x3FA5555555555555
DATA simd_p4<>+0x10(SB)/8, $0x3FA5555555555555
DATA simd_p4<>+0x18(SB)/8, $0x3FA5555555555555

DATA simd_p5<>+0x00(SB)/8, $0x3F81111111111111
DATA simd_p5<>+0x08(SB)/8, $0x3F81111111111111
DATA simd_p5<>+0x10(SB)/8, $0x3F81111111111111
DATA simd_p5<>+0x18(SB)/8, $0x3F81111111111111

DATA simd_p6<>+0x00(SB)/8, $0x3F56C16C16C16C17
DATA simd_p6<>+0x08(SB)/8, $0x3F56C16C16C16C17
DATA simd_p6<>+0x10(SB)/8, $0x3F56C16C16C16C17
DATA simd_p6<>+0x18(SB)/8, $0x3F56C16C16C16C17

DATA simd_p7<>+0x00(SB)/8, $0x3F2A01A01A01A01A
DATA simd_p7<>+0x08(SB)/8, $0x3F2A01A01A01A01A
DATA simd_p7<>+0x10(SB)/8, $0x3F2A01A01A01A01A
DATA simd_p7<>+0x18(SB)/8, $0x3F2A01A01A01A01A

GLOBL simd_log2e<>(SB), RODATA, $32
GLOBL simd_ln2hi<>(SB), RODATA, $32
GLOBL simd_ln2lo<>(SB), RODATA, $32
GLOBL simd_one<>(SB), RODATA, $32
GLOBL simd_half<>(SB), RODATA, $32
GLOBL simd_p2<>(SB), RODATA, $32
GLOBL simd_p3<>(SB), RODATA, $32
GLOBL simd_p4<>(SB), RODATA, $32
GLOBL simd_p5<>(SB), RODATA, $32
GLOBL simd_p6<>(SB), RODATA, $32
GLOBL simd_p7<>(SB), RODATA, $32

// func ExpVec4(dst, src *[4]float64)
// Process 4 exponentials in parallel using AVX
TEXT ·ExpVec4(SB), NOSPLIT, $0-16
    MOVQ dst+0(FP), DI
    MOVQ src+8(FP), SI
    
    // Load 4 input values into Y0
    VMOVUPD 0(SI), Y0
    
    // Range reduction: n = round(x * log2(e))
    VMOVUPD simd_log2e<>(SB), Y1
    VMULPD Y0, Y1, Y1         // Y1 = x * log2(e)
    
    // Round using ROUNDPD (supported by Go assembler)
    VROUNDPD $0, Y1, Y2       // Y2 = n (rounded to nearest)
    
    // Compute r = x - n*ln(2) using compensated summation
    VMOVUPD simd_ln2hi<>(SB), Y3
    VMULPD Y2, Y3, Y3         // Y3 = n * ln(2)_hi
    VSUBPD Y3, Y0, Y4         // Y4 = x - n*ln(2)_hi
    
    VMOVUPD simd_ln2lo<>(SB), Y3
    VMULPD Y2, Y3, Y3         // Y3 = n * ln(2)_lo
    VSUBPD Y3, Y4, Y4         // Y4 = r (reduced value)
    
    // Save n for later (Y2) and r (Y4)
    // Compute polynomial for exp(r)
    VMOVUPD Y4, Y5            // Y5 = r
    
    // Polynomial evaluation using Horner's method
    VMOVUPD simd_p7<>(SB), Y6
    VMULPD Y5, Y6, Y6         // r * p7
    VMOVUPD simd_p6<>(SB), Y7
    VADDPD Y7, Y6, Y6         // p6 + r*p7
    VMULPD Y5, Y6, Y6         // r * (p6 + r*p7)
    VMOVUPD simd_p5<>(SB), Y7
    VADDPD Y7, Y6, Y6
    VMULPD Y5, Y6, Y6
    VMOVUPD simd_p4<>(SB), Y7
    VADDPD Y7, Y6, Y6
    VMULPD Y5, Y6, Y6
    VMOVUPD simd_p3<>(SB), Y7
    VADDPD Y7, Y6, Y6
    VMULPD Y5, Y6, Y6
    VMOVUPD simd_p2<>(SB), Y7
    VADDPD Y7, Y6, Y6
    VMULPD Y5, Y6, Y6         // r * poly
    VMOVUPD simd_one<>(SB), Y7
    VADDPD Y7, Y6, Y6
    VMULPD Y5, Y6, Y6         // r * (1 + r*poly)
    VADDPD Y7, Y6, Y6         // 1 + r + r*poly = exp(r)
    
    // Now scale by 2^n
    // Extract each n value and compute 2^n
    // Since Go assembler doesn't support VCVTPD2DQ Y->X,
    // we'll do this lane by lane
    VEXTRACTF128 $0, Y2, X7   // Lower 2 n values
    VEXTRACTF128 $1, Y2, X8   // Upper 2 n values
    
    // Convert and scale lane 0
    CVTTSD2SL X7, AX
    ADDL $1023, AX
    SHLQ $52, AX
    MOVQ AX, X9
    
    // Lane 1  
    PSRLDQ $8, X7
    CVTTSD2SL X7, AX
    ADDL $1023, AX
    SHLQ $52, AX
    MOVQ AX, X10
    PSLLDQ $8, X10
    POR X10, X9               // X9 has lanes 0,1
    
    // Lane 2
    CVTTSD2SL X8, AX
    ADDL $1023, AX
    SHLQ $52, AX
    MOVQ AX, X10
    
    // Lane 3
    PSRLDQ $8, X8
    CVTTSD2SL X8, AX
    ADDL $1023, AX
    SHLQ $52, AX
    MOVQ AX, X11
    PSLLDQ $8, X11
    POR X11, X10              // X10 has lanes 2,3
    
    // Combine into Y7
    VINSERTF128 $0, X9, Y7, Y7
    VINSERTF128 $1, X10, Y7, Y7
    
    // Final multiply: exp(r) * 2^n
    VMULPD Y7, Y6, Y6
    
    // Store result
    VMOVUPD Y6, 0(DI)
    VZEROUPPER
    RET

// func ExpSlice(dst, src []float64)
// Process slice using Vec4 in a loop
TEXT ·ExpSlice(SB), NOSPLIT, $64-48
    MOVQ dst_base+0(FP), DI
    MOVQ dst_len+8(FP), R8
    MOVQ src_base+24(FP), SI
    MOVQ src_len+32(FP), R9
    
    // Use the smaller length
    CMPQ R8, R9
    CMOVQLT R8, R9
    MOVQ R9, R10          // R10 = total length
    
    // Process 4 at a time
    SHRQ $2, R9           // R9 = number of vec4 iterations
    TESTQ R9, R9
    JZ scalar_loop
    
vec_loop:
    // Load 4 values
    VMOVUPD 0(SI), Y0
    
    // Inline ExpVec4 logic
    VMOVUPD simd_log2e<>(SB), Y1
    VMULPD Y0, Y1, Y1
    VROUNDPD $0, Y1, Y2
    
    VMOVUPD simd_ln2hi<>(SB), Y3
    VMULPD Y2, Y3, Y3
    VSUBPD Y3, Y0, Y4
    VMOVUPD simd_ln2lo<>(SB), Y3
    VMULPD Y2, Y3, Y3
    VSUBPD Y3, Y4, Y4
    
    VMOVUPD Y4, Y5
    VMOVUPD simd_p7<>(SB), Y6
    VMULPD Y5, Y6, Y6
    VMOVUPD simd_p6<>(SB), Y7
    VADDPD Y7, Y6, Y6
    VMULPD Y5, Y6, Y6
    VMOVUPD simd_p5<>(SB), Y7
    VADDPD Y7, Y6, Y6
    VMULPD Y5, Y6, Y6
    VMOVUPD simd_p4<>(SB), Y7
    VADDPD Y7, Y6, Y6
    VMULPD Y5, Y6, Y6
    VMOVUPD simd_p3<>(SB), Y7
    VADDPD Y7, Y6, Y6
    VMULPD Y5, Y6, Y6
    VMOVUPD simd_p2<>(SB), Y7
    VADDPD Y7, Y6, Y6
    VMULPD Y5, Y6, Y6
    VMOVUPD simd_one<>(SB), Y7
    VADDPD Y7, Y6, Y6
    VMULPD Y5, Y6, Y6
    VADDPD Y7, Y6, Y6
    
    // Scale by 2^n (lane by lane)
    VEXTRACTF128 $0, Y2, X7
    VEXTRACTF128 $1, Y2, X8
    
    CVTTSD2SL X7, AX
    ADDL $1023, AX
    SHLQ $52, AX
    MOVQ AX, X9
    
    PSRLDQ $8, X7
    CVTTSD2SL X7, AX
    ADDL $1023, AX
    SHLQ $52, AX
    MOVQ AX, X10
    PSLLDQ $8, X10
    POR X10, X9
    
    CVTTSD2SL X8, AX
    ADDL $1023, AX
    SHLQ $52, AX
    MOVQ AX, X10
    
    PSRLDQ $8, X8
    CVTTSD2SL X8, AX
    ADDL $1023, AX
    SHLQ $52, AX
    MOVQ AX, X11
    PSLLDQ $8, X11
    POR X11, X10
    
    VINSERTF128 $0, X9, Y7, Y7
    VINSERTF128 $1, X10, Y7, Y7
    
    VMULPD Y7, Y6, Y6
    
    // Store 4 results
    VMOVUPD Y6, 0(DI)
    
    ADDQ $32, SI
    ADDQ $32, DI
    DECQ R9
    JNZ vec_loop
    
    VZEROUPPER

scalar_loop:
    // Handle remaining elements (0-3) using scalar operations
    MOVQ R10, R9
    ANDQ $3, R9
    TESTQ R9, R9
    JZ done
    
scalar_elem:
    // Inline scalar exp for remainder
    MOVSD 0(SI), X0
    
    MOVSD exp_log2e<>(SB), X1
    MULSD X0, X1
    MOVSD exp_half<>(SB), X2
    ADDSD X2, X1
    CVTTSD2SL X1, AX
    CVTSL2SD AX, X2
    
    MOVSD exp_ln2hi<>(SB), X3
    MOVSD X2, X4
    MULSD X3, X4
    MOVSD X0, X5
    SUBSD X4, X5
    MOVSD exp_ln2lo<>(SB), X3
    MULSD X2, X3
    SUBSD X3, X5
    
    MOVSD X5, X6
    MOVSD exp_p7<>(SB), X7
    MULSD X6, X7
    MOVSD exp_p6<>(SB), X8
    ADDSD X8, X7
    MULSD X6, X7
    MOVSD exp_p5<>(SB), X8
    ADDSD X8, X7
    MULSD X6, X7
    MOVSD exp_p4<>(SB), X8
    ADDSD X8, X7
    MULSD X6, X7
    MOVSD exp_p3<>(SB), X8
    ADDSD X8, X7
    MULSD X6, X7
    MOVSD exp_p2<>(SB), X8
    ADDSD X8, X7
    MULSD X6, X7
    MOVSD exp_one<>(SB), X8
    ADDSD X8, X7
    MULSD X6, X7
    ADDSD X8, X7
    
    MOVL $1023, BX
    ADDL BX, AX
    SHLQ $52, AX
    MOVQ AX, X8
    MULSD X8, X7
    
    MOVSD X7, 0(DI)
    
    ADDQ $8, SI
    ADDQ $8, DI
    DECQ R9
    JNZ scalar_elem

done:
    RET

// Scalar constants for remainder loop
DATA exp_log2e<>+0x00(SB)/8, $0x3FF71547652B82FE
DATA exp_ln2hi<>+0x00(SB)/8, $0x3FE62E42FEE00000
DATA exp_ln2lo<>+0x00(SB)/8, $0x3DEA39EF35793C76
DATA exp_one<>+0x00(SB)/8, $0x3FF0000000000000
DATA exp_half<>+0x00(SB)/8, $0x3FE0000000000000
DATA exp_p2<>+0x00(SB)/8, $0x3FE0000000000000
DATA exp_p3<>+0x00(SB)/8, $0x3FC5555555555555
DATA exp_p4<>+0x00(SB)/8, $0x3FA5555555555555
DATA exp_p5<>+0x00(SB)/8, $0x3F81111111111111
DATA exp_p6<>+0x00(SB)/8, $0x3F56C16C16C16C17
DATA exp_p7<>+0x00(SB)/8, $0x3F2A01A01A01A01A

GLOBL exp_log2e<>(SB), RODATA, $8
GLOBL exp_ln2hi<>(SB), RODATA, $8
GLOBL exp_ln2lo<>(SB), RODATA, $8
GLOBL exp_one<>(SB), RODATA, $8
GLOBL exp_half<>(SB), RODATA, $8
GLOBL exp_p2<>(SB), RODATA, $8
GLOBL exp_p3<>(SB), RODATA, $8
GLOBL exp_p4<>(SB), RODATA, $8
GLOBL exp_p5<>(SB), RODATA, $8
GLOBL exp_p6<>(SB), RODATA, $8
GLOBL exp_p7<>(SB), RODATA, $8


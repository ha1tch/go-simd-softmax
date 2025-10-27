// Fully SIMD-optimized softmax implementation
// Vectorizes: max finding, subtraction, exp, sum, and division
// Target: 2.3-2.5x speedup vs math.Exp baseline

#include "textflag.h"

// func SoftmaxFullSIMD(input, output []float64)
// Fully vectorized softmax with AVX
TEXT ·SoftmaxFullSIMD(SB), NOSPLIT, $0-48
    MOVQ input_base+0(FP), SI      // SI = input pointer
    MOVQ input_len+8(FP), CX       // CX = length
    MOVQ output_base+24(FP), DI    // DI = output pointer
    
    TESTQ CX, CX
    JE done
    
    // ==========================================
    // STEP 1: Find maximum using SIMD (4-way)
    // ==========================================
    
    // Initialize with first element broadcast to all lanes
    VMOVSD 0(SI), X0
    VBROADCASTSD X0, Y0            // Y0 = [input[0], input[0], input[0], input[0]]
    
    MOVQ CX, R8
    SHRQ $2, R8                     // R8 = num of vec4 iterations
    MOVQ $1, BX                     // BX = current position
    TESTQ R8, R8
    JZ scalar_max_remainder
    
simd_max_loop:
    CMPQ BX, CX
    JGE max_found
    
    // Process 4 elements at a time
    MOVQ BX, R9
    ADDQ $4, R9
    CMPQ R9, CX
    JG scalar_max_remainder
    
    VMOVUPD (SI)(BX*8), Y1         // Load 4 values
    VMAXPD Y1, Y0, Y0              // Y0 = max(Y0, Y1) for all 4 lanes
    ADDQ $4, BX
    JMP simd_max_loop

scalar_max_remainder:
    // Handle remaining elements < 4
    CMPQ BX, CX
    JGE max_found
    VMOVSD (SI)(BX*8), X1
    VMAXSD X1, X0, X0
    INCQ BX
    JMP scalar_max_remainder

max_found:
    // Reduce Y0 to scalar max in X0
    VEXTRACTF128 $1, Y0, X1        // Extract upper 2 values
    VMAXPD X1, X0, X0              // Max of 4 → 2 values
    VPERMILPD $1, X0, X1           // Swap lanes
    VMAXSD X1, X0, X0              // Final scalar max in X0
    
    // Now X0 contains the maximum value
    VBROADCASTSD X0, Y14           // Y14 = [max, max, max, max] for later use
    
    // ==========================================
    // STEP 2: Subtract max and compute exp (FUSED!)
    // Also accumulate sum in one pass
    // ==========================================
    
    VXORPD Y15, Y15, Y15           // Y15 = sum accumulator = [0, 0, 0, 0]
    
    MOVQ CX, R8
    SHRQ $2, R8                     // R8 = num of vec4 iterations
    XORQ BX, BX                     // BX = position
    TESTQ R8, R8
    JZ scalar_exp_remainder

simd_exp_loop:
    // Load 4 input values
    VMOVUPD (SI)(BX*8), Y0
    
    // Subtract max from all 4 values
    VSUBPD Y14, Y0, Y0             // Y0 = input - max
    
    // ===== Inline SIMD exp computation =====
    // Range reduction: n = round(x * log2(e))
    VMOVUPD simd_log2e<>(SB), Y1
    VMULPD Y0, Y1, Y1              // Y1 = x * log2(e)
    VROUNDPD $0, Y1, Y2            // Y2 = n (rounded)
    
    // Compute r = x - n*ln(2)
    VMOVUPD simd_ln2hi<>(SB), Y3
    VMULPD Y2, Y3, Y3
    VSUBPD Y3, Y0, Y4              // Y4 = x - n*ln(2)_hi
    VMOVUPD simd_ln2lo<>(SB), Y3
    VMULPD Y2, Y3, Y3
    VSUBPD Y3, Y4, Y4              // Y4 = r
    
    // Polynomial evaluation (Horner's method)
    VMOVUPD Y4, Y5                 // Y5 = r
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
    VADDPD Y7, Y6, Y6              // Y6 = exp(r)
    
    // Scale by 2^n (lane by lane - unavoidable)
    VEXTRACTF128 $0, Y2, X7
    VEXTRACTF128 $1, Y2, X8
    
    // Lane 0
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
    POR X10, X9
    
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
    POR X11, X10
    
    // Combine into Y7
    VINSERTF128 $0, X9, Y7, Y7
    VINSERTF128 $1, X10, Y7, Y7
    
    // Final multiply: exp(r) * 2^n
    VMULPD Y7, Y6, Y6              // Y6 = exp(input - max)
    
    // Store result
    VMOVUPD Y6, (DI)(BX*8)
    
    // Accumulate sum
    VADDPD Y6, Y15, Y15            // Y15 += exp values
    
    ADDQ $4, BX
    DECQ R8
    JNZ simd_exp_loop

scalar_exp_remainder:
    // First, reduce Y15 (SIMD accumulator) to scalar in X15
    VEXTRACTF128 $1, Y15, X1       // Extract upper 2 values
    VADDPD X1, X15, X15            // Add upper + lower
    VPERMILPD $1, X15, X1          // Swap lanes
    VADDSD X1, X15, X15            // X15 now has the SIMD sum
    
    // Handle remaining elements < 4 using scalar
    MOVQ CX, R8
    ANDQ $3, R8
    TESTQ R8, R8
    JZ sum_complete
    
scalar_exp_elem:
    MOVSD (SI)(BX*8), X0
    VSUBSD X14, X0, X0             // Subtract max
    
    // Scalar exp (inline from exp_amd64.s logic)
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
    
    MOVL $1023, R9
    ADDL R9, AX
    SHLQ $52, AX
    MOVQ AX, X8
    MULSD X8, X7
    
    MOVSD X7, (DI)(BX*8)
    VADDSD X7, X15, X15            // Now X15 is properly initialized!
    
    INCQ BX
    DECQ R8
    JNZ scalar_exp_elem

sum_complete:
    // X15 now contains the complete sum (SIMD + scalar remainder)
    // Broadcast sum for division
    VBROADCASTSD X15, Y15          // Y15 = [sum, sum, sum, sum]
    
    // ==========================================
    // STEP 4: Normalize (divide by sum) - SIMD
    // ==========================================
    
    MOVQ CX, R8
    SHRQ $2, R8
    XORQ BX, BX
    TESTQ R8, R8
    JZ scalar_div_remainder

simd_div_loop:
    VMOVUPD (DI)(BX*8), Y0         // Load 4 values
    VDIVPD Y15, Y0, Y0             // Divide all 4 by sum
    VMOVUPD Y0, (DI)(BX*8)         // Store result
    ADDQ $4, BX
    DECQ R8
    JNZ simd_div_loop

scalar_div_remainder:
    MOVQ CX, R8
    ANDQ $3, R8
    TESTQ R8, R8
    JZ done
    
scalar_div_elem:
    MOVSD (DI)(BX*8), X0
    VDIVSD X15, X0, X0
    MOVSD X0, (DI)(BX*8)
    INCQ BX
    DECQ R8
    JNZ scalar_div_elem

done:
    VZEROUPPER
    RET

// Constants (reuse from exp_avx2_amd64.s)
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
GLOBL simd_p2<>(SB), RODATA, $32
GLOBL simd_p3<>(SB), RODATA, $32
GLOBL simd_p4<>(SB), RODATA, $32
GLOBL simd_p5<>(SB), RODATA, $32
GLOBL simd_p6<>(SB), RODATA, $32
GLOBL simd_p7<>(SB), RODATA, $32

// Scalar constants for remainder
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

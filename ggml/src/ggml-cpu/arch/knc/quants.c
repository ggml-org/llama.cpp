/* Xeon PHI IMCI support. */
/* formatted by using emacs, with (M-x set-variable RET c-basic-offset RET 4 RET) executed. */
/* formatted by using emacs, with (M-x set-variable RET indent-tabs-mode RET nil RET) executed. */

// For uint32_t
#include <stdint.h>

// For size_t
#include <stdio.h>

// for memcpy
#include <string.h>

// Yes, we have to tell this header to actually export stuff.
#define GGML_COMMON_IMPL_C
#include "ggml-quants.h"
#include "ggml-impl.h"

// For block_q5_K and block_q8_K.
#include "ggml-common.h"

// Handle unused funcion arguments in a way that GCC does not warn about them.
#define UNUSED GGML_UNUSED

// For our vector types, and forward declarations.
#include "ggml-phi-knc-dot_q5_K_q8_K.h"

// We can fit 16 float32s in a single vector register.
#define GGML_F32_EPR 16

/* Clear a vector of 16 floats. */
void GGML_F32x16_VEC_ZERO(float32x16_t *target)
{
    __asm__ __volatile__ (
                          "vpxord\t%%zmm0,\t%%zmm0,\t%%zmm0\n\t" // use an xor to clear zmm0.
                          "vmovaps\t\t%%zmm0,\t%[RES]\n\t"
                          : [RES]  "+m"  (*target)
			  :
                          : "zmm0", "memory");
}

/* convert many FP16s to FP32s. */
void GGML_PHI_FP16_TO_FP32_ROW(const ggml_fp16_t * x, float * y, int n)
{
    int i = 0;

    // Handle the aligned part..
    if ((((uintptr_t) x & 31) == 0) && (((uintptr_t) y & 63) == 0)) {

      // 64 FP16s in (128 bytes = 2 cache lines), 64 FP32s out (256 bytes = 4 cache lines).
      for (; i + 64 <= n; i += 64) {
	__asm__ __volatile__ (
			      "vprefetch0\t(%[SRC])\n\t"
			      "vprefetch0\t64(%[SRC])\n\t"
			      "vmovaps\t(%[SRC])%{float16%},\t%%zmm1\n\t"    // load + up-convert, 4 x 16.
			      "vmovaps\t32(%[SRC])%{float16%},\t%%zmm2\n\t"
			      "vmovaps\t64(%[SRC])%{float16%},\t%%zmm3\n\t"
			      "vmovaps\t96(%[SRC])%{float16%},\t%%zmm4\n\t"
			      "vmovaps\t%%zmm1,\t(%[DST])\n\t"             // full-cache-line stores:
			      "vmovaps\t%%zmm2,\t64(%[DST])\n\t"           // no need to fetch the destination first.
			      "vmovaps\t%%zmm3,\t128(%[DST])\n\t"
			      "vmovaps\t%%zmm4,\t192(%[DST])\n\t"
			      :
			      : [SRC] "r" (x + i),
				[DST] "r" (y + i)
			      : "zmm1", "zmm2", "zmm3", "zmm4", "memory");
      }

      // what is left over, 16 at a time.
      for (; i + 16 <= n; i += 16) {
	__asm__ __volatile__ (
			      "vmovaps\t%[SRC]%{float16%},\t%%zmm1\n\t"  // load 16 FP16s, up-converting to 16 FP32s.
			      "vmovaps\t\t%%zmm1,\t%[DST]\n\t"          // store 16 FP32s.
			      : [DST] "=m" (*(float (*)[16]) (y + i))
			      : [SRC]  "m" (*(const ggml_fp16_t (*)[16]) (x + i))
			      : "zmm1");
      }
    }

    // and the remainder.
    for (; i < n; i++) {
        y[i] = ggml_fp16_to_fp32(x[i]);
    }
}

/* Convert a FP32 to a FP16. */
inline ggml_fp16_t GGML_PHI_FP32_TO_FP16_INLINE(float src)
{
    uint32_t mask=0x0001;

    // we declare this as an array, so it ends up in a different memory section.
    ggml_fp16_t f16[1] __attribute__((aligned(64)));

    __asm__ __volatile__ (
                          "kmov\t%[M],\t%%k1\n\t"
                          "vbroadcastss\t%[SRC],\t%%zmm1%{%%k1%}\n\t"
                          "vmovaps\t\t%%zmm1%{float16%},\t%[DST]%{%%k1%}\n\t"
                          : [DST]  "+m"  (f16)
                          : [SRC]   "m"  (src),
                            [M]     "r"  (mask)
                          : "zmm1", "memory", "k1");
    return f16[0];
}

/* convert many FP32s to FP16s. */
void GGML_PHI_FP32_TO_FP16_ROW(const float * x, ggml_fp16_t * y, int n)
{
    int i = 0;

    if ((((uintptr_t) x & 63) == 0) && (((uintptr_t) y & 31) == 0)) {
        // 64 FP32s in (256 bytes = 4 cache lines), 64 FP16s out (128 bytes = 2 cache lines).
        // The stores only fill half a cache line each, so the no-read hint can't be used;
        // instead, prefetch the destination with intent to write (vprefetche1).
        for (; i + 64 <= n; i += 64) {
	  __asm__ __volatile__ (
				"vprefetch0\t(%[SRC])\n\t"                     // near: source into L1.
				"vprefetch0\t64(%[SRC])\n\t"
				"vprefetch0\t128(%[SRC])\n\t"
				"vprefetch0\t192(%[SRC])\n\t"
				"vmovaps\t\t(%[SRC]),\t%%zmm1\n\t"             // load, 4 x 16.
				"vmovaps\t\t64(%[SRC]),\t%%zmm2\n\t"
				"vmovaps\t\t128(%[SRC]),\t%%zmm3\n\t"
				"vmovaps\t\t192(%[SRC]),\t%%zmm4\n\t"
				"vmovaps\t\t%%zmm1%{float16%},\t(%[DST])\n\t"  // store + down-convert, 4 x 16.
				"vmovaps\t\t%%zmm2%{float16%},\t32(%[DST])\n\t"
				"vmovaps\t\t%%zmm3%{float16%},\t64(%[DST])\n\t"
				"vmovaps\t\t%%zmm4%{float16%},\t96(%[DST])\n\t"
				:
				: [SRC] "r" (x + i),
				  [DST] "r" (y + i)
				: "zmm1", "zmm2", "zmm3", "zmm4", "memory");
	}

        // what is left over, 16 at a time.
        for (; i + 16 <= n; i += 16) {
	  __asm__ __volatile__ (
				"vmovaps\t\t(%[SRC]),\t%%zmm2\n\t"
				"vmovaps\t\t%%zmm2%{float16%},\t(%[DST])\n\t"
				:
				: [SRC] "r" (x + i),
				  [DST] "r" (y + i)
				: "zmm2", "memory");
	}
    }

    // and the remainder
    for (; i < n; i++) {
        y[i] = GGML_PHI_FP32_TO_FP16_INLINE(x[i]);
    }
}


// Prefetch distances for x, in bytes ahead of the current block. One block_q5_K is 176 bytes.
// If the 1x1 kernel (version 2 or newer) already defined them, use the same values.
// Plain numbers only: they are pasted into the assembly. Starting values: tune them with bench-phi-knc.
#ifndef GGML_PHI_Q5K_PF_L1
#define GGML_PHI_Q5K_PF_L1  176   /* vprefetch0, into L1: the next block.     */
#endif
#ifndef GGML_PHI_Q5K_PF_L2
#define GGML_PHI_Q5K_PF_L2 1056   /* vprefetch1, into L2: six blocks ahead.   */
#endif
#ifndef GGML_PHI_Q5K_STR
#define GGML_PHI_Q5K_STR_(x) #x
#define GGML_PHI_Q5K_STR(x) GGML_PHI_Q5K_STR_(x)
#endif
#define Q5K_PF2_L1 GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L1)
#define Q5K_PF2_L2 GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L2)
#ifndef GGML_PHI_Q5K_PF1_L2
#define GGML_PHI_Q5K_PF1_L2 2112   /* vprefetch1 of the 1x1 kernel: 12 blocks ahead, measured best for tg. */
#endif
#define Q5K_PF1_L2 GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF1_L2)   /* vprefetch1 distance of the 1x1 kernel (token generation). */

// The assembly below addresses the block members by offset. Make sure they are where we think they are.
_Static_assert(offsetof(block_q5_K, d)  ==  0, "block_q5_K.d moved");
_Static_assert(offsetof(block_q5_K, qh) == 16, "block_q5_K.qh moved");
_Static_assert(offsetof(block_q5_K, qs) == 48, "block_q5_K.qs moved");
_Static_assert(offsetof(block_q8_K, d)  ==  0, "block_q8_K.d moved");
_Static_assert(offsetof(block_q8_K, qs) ==  4, "block_q8_K.qs moved");

// Unpack one super-block of 256 5 bit values, multiply them by the 256 8 bit values of y,
// scale each group of 32 products by its 6 bit scale, and add (sum * x->d * y->d) into res.
// scale: the 8 unpacked scales of this super-block.
__attribute__((noinline))
void GGML_Q5K_Q8K_BLOCK_FMA (const block_q5_K * x, const block_q8_K * y, const uint8_t * scale, float32x16_t * res)
{
  static const uint8_t lowmask = 0x0F;
  static const uint8_t bit5 = 0x10;
  static const uint8_t m = 1;
  uint64_t q8offset = ((uint64_t) y->qs) & 0x3f;

  __asm__ __volatile__ (
			// Prefetch the weights only: y is the same for every row, it stays in the L1 cache.
			"vprefetch0\t" Q5K_PF2_L1 "(%[X])\n\t"
			"vprefetch0\t" Q5K_PF2_L1 "+64(%[X])\n\t"
			"vprefetch0\t" Q5K_PF2_L1 "+128(%[X])\n\t"
			"vprefetch1\t" Q5K_PF1_L2 "(%[X])\n\t"
			"vprefetch1\t" Q5K_PF1_L2 "+64(%[X])\n\t"
			"vprefetch1\t" Q5K_PF1_L2 "+128(%[X])\n\t"
			"lea\t48(%[X]),\t%%r8\n\t"                          // r8: our packed 4 bit values (x->qs).
			"mov\t%[SCALE],\t%%r9\n\t"                          // r9: our scales.
			"lea\t4(%[Y]),\t%%r11\n\t"                          // r11: our 8 bit values (y->qs), for vloadunpackld.
			"mov\t$0,\t%%ecx\n\t"
			"mov\t%%r11,\t%%r15\n\t"                            // Use r12-r15 to store the addresses for vloadunpackhd.
			"mov\t%%r11,\t%%r14\n\t"
			"mov\t%%r11,\t%%r13\n\t"
			"mov\t%%r11,\t%%r12\n\t"
			"mov\t%[OFFSET],\t%%r10\n\t"
			"cmp\t$32,%%r10\n\t"                                // Examine OFFSET, and decide which (if any) of the vloadunpackhd invocations needs to be increased by 64.
			"jl\t10f\n\t"
			"cmp\t$48,%%r10\n\t"
			"jl\t11f\n\t"
			"add\t$64,%%r12\n\t"                                // Greater than 47.
			"jmp\t14f\n\t"
			"11:\n\t"
			"add\t$64,%%r13\n\t"                                // Between 48 and 31.
			"jmp\t14f\n\t"
			"10:\n\t"                                           // Less than 32...
			"cmp\t$16,%%r10\n\t"
			"jz\t14f\n\t"                                       // Sixteen.
			"jl\t13f\n\t"
			"add\t$64,%%r14\n\t"                                // Between 32 and 15.
			"jmp\t14f\n\t"
			"13:\n\t"
			"add\t$64,%%r15\n\t"                                // Between 16 and zero.
			"14:\n\t"
			"vpbroadcastd\t%[MASK]%{uint8%},\t%%zmm0\n\t"       // Load our mask.
			"vpbroadcastd\t%[BIT5]%{uint8%},\t%%zmm1\n\t"       // Load the bit we want to add (conditionally).
			"vpbroadcastd\t%[M]%{uint8%},\t%%zmm2\n\t"          // Select which bit we want to test for. Start with bit 1.
			"vmovdqa32\t16(%[X])%{uint8%},\t%%zmm3\n\t"         // Load 16 sets of 8 packed single bits (x->qh).
			"vmovdqa32\t32(%[X])%{uint8%},\t%%zmm4\n\t"         // Load the next 16 sets of 8 packed single bits.
			"vpxord\t%%zmm7,\t%%zmm7,\t%%zmm7\n\t"              // Empty our result.

			"1:\n\t"                                            // One pass: 32 bytes of 4 bit pairs -> 64 5 bit values, times 64 8 bit values.
			"inc\t%%ecx\n\t"                                    // We are in our loop, increment our counter.

			// Unpack. zmm8, zmm9: the low nibbles (values 0-31). zmm10, zmm11: the high nibbles (values 32-63).
			"vptestmd\t%%zmm3,\t%%zmm2,\t%%k1\n\t"              // Test to see if our selected bit is set.
			"vptestmd\t%%zmm4,\t%%zmm2,\t%%k2\n\t"
			"vmovdqa32\t(%%r8)%{uint8%},\t%%zmm5\n\t"           // Load 16 bytes. Each holds two 4 bit sequences.
			"vmovdqa32\t16(%%r8)%{uint8%},\t%%zmm6\n\t"         // Load the next 16 bytes.
			"vpslld\t$1,\t%%zmm2,\t%%zmm2\n\t"                  // Select the next bit to test for.
			"vpandd\t%%zmm0,\t%%zmm5,\t%%zmm8\n\t"              // Apply a mask, storing the low four bits into a vector.
			"vpandd\t%%zmm0,\t%%zmm6,\t%%zmm9\n\t"
			"vpord\t%%zmm1,\t%%zmm8,\t%%zmm8%{%%k1%}\n\t"       // Turn on bit 5 for all values that passed the prior test.
			"vpord\t%%zmm1,\t%%zmm9,\t%%zmm9%{%%k2%}\n\t"
			"vptestmd\t%%zmm3,\t%%zmm2,\t%%k1\n\t"              // Test to see if our (next) selected bit is set.
			"vptestmd\t%%zmm4,\t%%zmm2,\t%%k2\n\t"
			"vpsrld\t$4,\t%%zmm5,\t%%zmm10\n\t"                 // The high four bits.
			"vpsrld\t$4,\t%%zmm6,\t%%zmm11\n\t"
			"vpslld\t$1,\t%%zmm2,\t%%zmm2\n\t"                  // Select the next bit to test for.
			"vpord\t%%zmm1,\t%%zmm10,\t%%zmm10%{%%k1%}\n\t"     // Turn on bit 5 for all values that passed the prior test.
			"vpord\t%%zmm1,\t%%zmm11,\t%%zmm11%{%%k2%}\n\t"

			// Load 64 8 bit values. Upscale them from int8 to int32.
			"vloadunpackld\t\t(%%r11)%{sint8%},\t%%zmm12\n\t"
			"vloadunpackld\t\t16(%%r11)%{sint8%},\t%%zmm13\n\t"
			"vloadunpackld\t\t32(%%r11)%{sint8%},\t%%zmm14\n\t"
			"vloadunpackld\t\t48(%%r11)%{sint8%},\t%%zmm15\n\t"
			//			"vprefetch1\t128(%%r11)\n\t"                        // Prepare for a run-through.
			"add\t$64,\t%%r11\n\t"
			"vloadunpackhd\t\t(%%r12)%{sint8%},\t%%zmm12\n\t"
			"add\t$64,\t%%r12\n\t"
			"vloadunpackhd\t\t16(%%r13)%{sint8%},\t%%zmm13\n\t"
			"add\t$64,\t%%r13\n\t"
			"vloadunpackhd\t\t32(%%r14)%{sint8%},\t%%zmm14\n\t"
			"add\t$64,\t%%r14\n\t"
			"vloadunpackhd\t\t48(%%r15)%{sint8%},\t%%zmm15\n\t"
			"add\t$64,\t%%r15\n\t"

			// Multiply, straight out of the registers: no trip through memory.
			"vpmulld\t%%zmm12,\t%%zmm8,\t%%zmm8\n\t"
			"vpmulld\t%%zmm13,\t%%zmm9,\t%%zmm9\n\t"
			"vpmulld\t%%zmm14,\t%%zmm10,\t%%zmm10\n\t"
			"vpmulld\t%%zmm15,\t%%zmm11,\t%%zmm11\n\t"

			"vpbroadcastd\t(%%r9)%{uint8%},\t%%zmm5\n\t"        // Load the scale for values 0-31.
			"vpbroadcastd\t1(%%r9)%{uint8%},\t%%zmm6\n\t"       // Load the scale for values 32-63.
			"add\t$2,\t%%r9\n\t"
			"add\t$32,\t%%r8\n\t"
			"cmp\t$4,\t%%ecx\n\t"                               // See if this is our last run-through.
			"vpmadd231d\t%%zmm8,\t%%zmm5,\t%%zmm7\n\t"          // Perform our multiply-adds.
			"vpmadd231d\t%%zmm9,\t%%zmm5,\t%%zmm7\n\t"
			"vpmadd231d\t%%zmm10,\t%%zmm6,\t%%zmm7\n\t"
			"vpmadd231d\t%%zmm11,\t%%zmm6,\t%%zmm7\n\t"
			"jl\t1b\n\t"

			"vbroadcastss\t(%[Y]),\t%%zmm3\n\t"                 // Load the scale factors coresponding to the two input vectors (y->d, x->d).
			"vbroadcastss\t(%[X])%{float16%},\t%%zmm4\n\t"
			"vmulps\t%%zmm3,\t%%zmm4,\t%%zmm5\n\t"              // Prepare the factor we're going to multiply the result by..
			"vmovaps\t\t(%[RES]),\t%%zmm6\n\t"                  // Load our inital state from sum..
			"vcvtfxpntdq2ps\t$0,%%zmm7,\t%%zmm9\n\t"            // Convert our ints to floats.
			"vfmadd231ps\t%%zmm5,\t%%zmm9,\t%%zmm6\n\t"         // Perform a fused multiply add.
			// The min part, spread over the lanes: lane 2k gets (bsums[2k] + bsums[2k+1]) * mins[k].
			"vbroadcastss\t2(%[X])%{float16%},\t%%zmm4\n\t"     // x->dmin
			"vmulps\t%%zmm3,\t%%zmm4,\t%%zmm5\n\t"              // dmin * y->d
			"vloadunpackld\t260(%[Y])%{sint16%},\t%%zmm10\n\t"  // y->bsums, 16 x int16 as int32.
			"vloadunpackhd\t324(%[Y])%{sint16%},\t%%zmm10\n\t"
			"vpaddd\t%%zmm10%{cdab%},\t%%zmm10,\t%%zmm10\n\t"   // lane 2k: bsums[2k] + bsums[2k+1].
			"mov\t$0x5555,\t%%r8d\n\t"                          // A mask with the even lanes.
			"kmov\t%%r8d,\t%%k1\n\t"
			"vpxord\t%%zmm11,\t%%zmm11,\t%%zmm11\n\t"           // The odd lanes stay 0.
			"vloadunpackld\t8(%[SCALE])%{uint8%},\t%%zmm11%{%%k1%}\n\t"   // mins[k] in lane 2k.
			"vloadunpackhd\t72(%[SCALE])%{uint8%},\t%%zmm11%{%%k1%}\n\t"
			"vpmulld\t%%zmm11,\t%%zmm10,\t%%zmm12\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm12,\t%%zmm12\n\t"
			"vfnmadd231ps\t%%zmm5,\t%%zmm12,\t%%zmm6\n\t"       // res -= dmin * y->
			"vmovaps\t\t%%zmm6,\t(%[RES])\n\t"                  // Save the result.
			:
			: [X]      "r" (x),
			  [Y]      "r" (y),
			  [SCALE]  "r" (scale),
			  [RES]    "r" (res),
			  [OFFSET] "m" (q8offset),
			  [MASK]   "m" (lowmask),
			  [BIT5]   "m" (bit5),
			  [M]      "m" (m)
			: "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "cc", "ecx", "k1", "k2", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15", "memory");
}


// Four dot products of one super-block: res[0] += x0.y0, res[1] += x1.y0, res[2] += x0.y1, res[3] += x1.y1.
// scale0, scale1: the 8 unpacked scales of x0 and x1.
__attribute__((noinline))
void GGML_Q5K_Q8K_BLOCK_FMA_2x2 (const block_q5_K * x0, const block_q5_K * x1,
				 const block_q8_K * y0, const block_q8_K * y1,
				 const uint8_t * scale0, const uint8_t * scale1,
				 float32x16_t * res)
{
  static const uint8_t lowmask = 0x0F;
  static const uint8_t bit5 = 0x10;
  static const uint8_t m = 1;
  static const uint8_t mask6 = 0x3F;
  static const int32_t idxA[16] __attribute__((aligned(64))) = { 0, 1, 2, 3,  8, 9, 10, 11,  4, 5, 6, 7,  8, 9, 10, 11 };
  static const int32_t idxB[16] __attribute__((aligned(64))) = { 0, 0, 0, 0,  0, 1, 2, 3,    0, 0, 0, 0,  4, 5, 6, 7 };

  __asm__ __volatile__ (
			// Prefetch the weights only: y is the same for every row, it stays in the L1 cache.
			"vprefetch0\t" Q5K_PF2_L1 "(%[X0])\n\t"
			"vprefetch0\t" Q5K_PF2_L1 "+64(%[X0])\n\t"
			"vprefetch0\t" Q5K_PF2_L1 "+128(%[X0])\n\t"
			"vprefetch0\t" Q5K_PF2_L1 "(%[X1])\n\t"
			"vprefetch0\t" Q5K_PF2_L1 "+64(%[X1])\n\t"
			"vprefetch0\t" Q5K_PF2_L1 "+128(%[X1])\n\t"
			"vprefetch1\t" Q5K_PF2_L2 "(%[X0])\n\t"
			"vprefetch1\t" Q5K_PF2_L2 "+64(%[X0])\n\t"
			"vprefetch1\t" Q5K_PF2_L2 "+128(%[X0])\n\t"
			"vprefetch1\t" Q5K_PF2_L2 "(%[X1])\n\t"
			"vprefetch1\t" Q5K_PF2_L2 "+64(%[X1])\n\t"
			"vprefetch1\t" Q5K_PF2_L2 "+128(%[X1])\n\t"
			"lea\t48(%[X0]),\t%%r8\n\t"                         // r8:  x0->qs, the packed 4 bit values.
			"lea\t48(%[X1]),\t%%r9\n\t"                         // r9:  x1->qs.
			"lea\t4(%[Y0]),\t%%r10\n\t"                         // r10: y0->qs, the 8 bit values.
			"lea\t4(%[Y1]),\t%%r11\n\t"                         // r11: y1->qs.
			"mov\t%[SCALE0],\t%%r12\n\t"                        // r12: scales of x0.
			"mov\t%[SCALE1],\t%%r13\n\t"                        // r13: scales of x1.
			"mov\t$0,\t%%ecx\n\t"
			// Unpack the 6 bit scales and mins of x0 and x1 (like GGML_PHI_Q5K_SCALES), and store them
			// as bytes at SCALE0 and SCALE1: scales in bytes 0-7, mins in bytes 8-15.
			"vloadunpackld\t4(%[X0])%{uint8%},\t%%zmm5\n\t"     // x0->scales, one byte per lane (lanes 12-15: qh, unused).
			"vloadunpackhd\t68(%[X0])%{uint8%},\t%%zmm5\n\t"
			"vloadunpackld\t4(%[X1])%{uint8%},\t%%zmm6\n\t"     // x1->scales.
			"vloadunpackhd\t68(%[X1])%{uint8%},\t%%zmm6\n\t"
			"vmovdqa32\t%[IDXA],\t%%zmm7\n\t"                   // Where each output byte's low bits come from,
			"vmovdqa32\t%[IDXB],\t%%zmm8\n\t"                   // and where its top two bits come from.
			"vpermd\t%%zmm5,\t%%zmm7,\t%%zmm9\n\t"              // x0: low bits.
			"vpermd\t%%zmm5,\t%%zmm8,\t%%zmm10\n\t"             // x0: top bits.
			"vpermd\t%%zmm6,\t%%zmm7,\t%%zmm11\n\t"             // x1: low bits.
			"vpermd\t%%zmm6,\t%%zmm8,\t%%zmm12\n\t"             // x1: top bits.
			"mov\t$0xF000,\t%%ecx\n\t"                          // Lanes 12-15: mins 4-7.
			"kmov\t%%ecx,\t%%k3\n\t"
			"mov\t$0xF0F0,\t%%ecx\n\t"                          // Lanes 4-7 and 12-15: the values built from two parts.
			"kmov\t%%ecx,\t%%k4\n\t"
			"vpbroadcastd\t%[MASK]%{uint8%},\t%%zmm13\n\t"      // 0x0F
			"vpbroadcastd\t%[MASK6]%{uint8%},\t%%zmm14\n\t"     // 0x3F
			"vpsrld\t$4,\t%%zmm9,\t%%zmm9%{%%k3%}\n\t"          // mins 4-7 take the high nibble.
			"vpsrld\t$4,\t%%zmm11,\t%%zmm11%{%%k3%}\n\t"
			"vpsrld\t$6,\t%%zmm10,\t%%zmm10\n\t"                // The top two bits of the other byte..
			"vpsrld\t$6,\t%%zmm12,\t%%zmm12\n\t"
			"vpslld\t$4,\t%%zmm10,\t%%zmm10\n\t"                // ..become bits 4 and 5.
			"vpslld\t$4,\t%%zmm12,\t%%zmm12\n\t"
			"vpandd\t%%zmm14,\t%%zmm9,\t%%zmm15\n\t"            // All lanes: the low 6 bits (right for lanes 0-3, 8-11).
			"vpandd\t%%zmm14,\t%%zmm11,\t%%zmm16\n\t"
			"vpandd\t%%zmm13,\t%%zmm9,\t%%zmm15%{%%k4%}\n\t"    // Lanes 4-7, 12-15: the low 4 bits..
			"vpandd\t%%zmm13,\t%%zmm11,\t%%zmm16%{%%k4%}\n\t"
			"vpord\t%%zmm10,\t%%zmm15,\t%%zmm15%{%%k4%}\n\t"    // ..plus the top two.
			"vpord\t%%zmm12,\t%%zmm16,\t%%zmm16%{%%k4%}\n\t"
			"vmovdqa32\t%%zmm15%{uint8%},\t(%[SCALE0])\n\t"     // Store as 16 bytes.
			"vmovdqa32\t%%zmm16%{uint8%},\t(%[SCALE1])\n\t"
			"mov\t$0,\t%%ecx\n\t"                               // Our loop counter again.
			"vpbroadcastd\t%[MASK]%{uint8%},\t%%zmm0\n\t"       // Load our mask.
			"vpbroadcastd\t%[BIT5]%{uint8%},\t%%zmm1\n\t"       // Load the bit we want to add (conditionally).
			"vpbroadcastd\t%[M]%{uint8%},\t%%zmm2\n\t"          // Select which bit we want to test for. Start with bit 1.
			"vmovdqa32\t16(%[X0])%{uint8%},\t%%zmm3\n\t"        // x0->qh: 16 sets of 8 packed single bits.
			"vmovdqa32\t32(%[X0])%{uint8%},\t%%zmm4\n\t"        // x0->qh: the next 16 sets.
			"vmovdqa32\t16(%[X1])%{uint8%},\t%%zmm16\n\t"       // x1->qh.
			"vmovdqa32\t32(%[X1])%{uint8%},\t%%zmm17\n\t"
			"vpxord\t%%zmm7,\t%%zmm7,\t%%zmm7\n\t"              // Empty our four results: x0.y0,
			"vpxord\t%%zmm28,\t%%zmm28,\t%%zmm28\n\t"           //                         x1.y0,
			"vpxord\t%%zmm29,\t%%zmm29,\t%%zmm29\n\t"           //                         x0.y1,
			"vpxord\t%%zmm30,\t%%zmm30,\t%%zmm30\n\t"           //                         x1.y1.
			
			"1:\n\t"                                            // One pass: 64 values of x0 and x1, times 64 values of y0 and y1.
			"inc\t%%ecx\n\t"
			
			// Unpack x0 into zmm8-zmm11 and x1 into zmm20-zmm23. Low nibbles first (values 0-31).
			"vptestmd\t%%zmm3,\t%%zmm2,\t%%k1\n\t"              // Is our selected bit set?
			"vptestmd\t%%zmm4,\t%%zmm2,\t%%k2\n\t"
			"vptestmd\t%%zmm16,\t%%zmm2,\t%%k3\n\t"
			"vptestmd\t%%zmm17,\t%%zmm2,\t%%k4\n\t"
			"vmovdqa32\t(%%r8)%{uint8%},\t%%zmm5\n\t"           // 16 bytes of x0, each holding two 4 bit values.
			"vmovdqa32\t16(%%r8)%{uint8%},\t%%zmm6\n\t"
			"vmovdqa32\t(%%r9)%{uint8%},\t%%zmm18\n\t"          // The same for x1.
			"vmovdqa32\t16(%%r9)%{uint8%},\t%%zmm19\n\t"
			"vpslld\t$1,\t%%zmm2,\t%%zmm2\n\t"                  // Select the next bit to test for.
			"vpandd\t%%zmm0,\t%%zmm5,\t%%zmm8\n\t"              // The low four bits.
			"vpandd\t%%zmm0,\t%%zmm6,\t%%zmm9\n\t"
			"vpandd\t%%zmm0,\t%%zmm18,\t%%zmm20\n\t"
			"vpandd\t%%zmm0,\t%%zmm19,\t%%zmm21\n\t"
			"vpord\t%%zmm1,\t%%zmm8,\t%%zmm8%{%%k1%}\n\t"       // Turn on bit 5 where the test passed.
			"vpord\t%%zmm1,\t%%zmm9,\t%%zmm9%{%%k2%}\n\t"
			"vpord\t%%zmm1,\t%%zmm20,\t%%zmm20%{%%k3%}\n\t"
			"vpord\t%%zmm1,\t%%zmm21,\t%%zmm21%{%%k4%}\n\t"
			// High nibbles (values 32-63).
			"vptestmd\t%%zmm3,\t%%zmm2,\t%%k1\n\t"
			"vptestmd\t%%zmm4,\t%%zmm2,\t%%k2\n\t"
			"vptestmd\t%%zmm16,\t%%zmm2,\t%%k3\n\t"
			"vptestmd\t%%zmm17,\t%%zmm2,\t%%k4\n\t"
			"vpsrld\t$4,\t%%zmm5,\t%%zmm10\n\t"                 // The high four bits.
			"vpsrld\t$4,\t%%zmm6,\t%%zmm11\n\t"
			"vpsrld\t$4,\t%%zmm18,\t%%zmm22\n\t"
			"vpsrld\t$4,\t%%zmm19,\t%%zmm23\n\t"
			"vpslld\t$1,\t%%zmm2,\t%%zmm2\n\t"                  // Select the next bit to test for.
			"vpord\t%%zmm1,\t%%zmm10,\t%%zmm10%{%%k1%}\n\t"
			"vpord\t%%zmm1,\t%%zmm11,\t%%zmm11%{%%k2%}\n\t"
			"vpord\t%%zmm1,\t%%zmm22,\t%%zmm22%{%%k3%}\n\t"
			"vpord\t%%zmm1,\t%%zmm23,\t%%zmm23%{%%k4%}\n\t"
			
			// Scale the unpacked values once, so both y vectors can use them.
			"vpbroadcastd\t(%%r12)%{uint8%},\t%%zmm5\n\t"       // x0: scale for values 0-31,
			"vpbroadcastd\t1(%%r12)%{uint8%},\t%%zmm6\n\t"      //     and for values 32-63.
			"vpbroadcastd\t(%%r13)%{uint8%},\t%%zmm18\n\t"      // x1: the same.
			"vpbroadcastd\t1(%%r13)%{uint8%},\t%%zmm19\n\t"
			"vpmulld\t%%zmm5,\t%%zmm8,\t%%zmm8\n\t"
			"vpmulld\t%%zmm5,\t%%zmm9,\t%%zmm9\n\t"
			"vpmulld\t%%zmm6,\t%%zmm10,\t%%zmm10\n\t"
			"vpmulld\t%%zmm6,\t%%zmm11,\t%%zmm11\n\t"
			"vpmulld\t%%zmm18,\t%%zmm20,\t%%zmm20\n\t"
			"vpmulld\t%%zmm18,\t%%zmm21,\t%%zmm21\n\t"
			"vpmulld\t%%zmm19,\t%%zmm22,\t%%zmm22\n\t"
			"vpmulld\t%%zmm19,\t%%zmm23,\t%%zmm23\n\t"
			
			// Load 64 8 bit values of y0 into zmm12-zmm15, and of y1 into zmm24-zmm27, as int32.
			"vloadunpackld\t\t(%%r10)%{sint8%},\t%%zmm12\n\t"
			"vloadunpackhd\t\t64(%%r10)%{sint8%},\t%%zmm12\n\t"
			"vloadunpackld\t\t16(%%r10)%{sint8%},\t%%zmm13\n\t"
			"vloadunpackhd\t\t80(%%r10)%{sint8%},\t%%zmm13\n\t"
			"vloadunpackld\t\t32(%%r10)%{sint8%},\t%%zmm14\n\t"
			"vloadunpackhd\t\t96(%%r10)%{sint8%},\t%%zmm14\n\t"
			"vloadunpackld\t\t48(%%r10)%{sint8%},\t%%zmm15\n\t"
			"vloadunpackhd\t\t112(%%r10)%{sint8%},\t%%zmm15\n\t"
			"vloadunpackld\t\t(%%r11)%{sint8%},\t%%zmm24\n\t"
			"vloadunpackhd\t\t64(%%r11)%{sint8%},\t%%zmm24\n\t"
			"vloadunpackld\t\t16(%%r11)%{sint8%},\t%%zmm25\n\t"
			"vloadunpackhd\t\t80(%%r11)%{sint8%},\t%%zmm25\n\t"
			"vloadunpackld\t\t32(%%r11)%{sint8%},\t%%zmm26\n\t"
			"vloadunpackhd\t\t96(%%r11)%{sint8%},\t%%zmm26\n\t"
			"vloadunpackld\t\t48(%%r11)%{sint8%},\t%%zmm27\n\t"
			"vloadunpackhd\t\t112(%%r11)%{sint8%},\t%%zmm27\n\t"
			
			"add\t$32,\t%%r8\n\t"                               // Move on, while the loads complete.
			"add\t$32,\t%%r9\n\t"
			"add\t$64,\t%%r10\n\t"
			"add\t$64,\t%%r11\n\t"
			"add\t$2,\t%%r12\n\t"
			"add\t$2,\t%%r13\n\t"
			"cmp\t$4,\t%%ecx\n\t"                               // See if this is our last run-through.
			
			// Sixteen multiply-adds: the reason for this kernel.
			"vpmadd231d\t%%zmm12,\t%%zmm8,\t%%zmm7\n\t"         // x0.y0
			"vpmadd231d\t%%zmm13,\t%%zmm9,\t%%zmm7\n\t"
			"vpmadd231d\t%%zmm14,\t%%zmm10,\t%%zmm7\n\t"
			"vpmadd231d\t%%zmm15,\t%%zmm11,\t%%zmm7\n\t"
			"vpmadd231d\t%%zmm12,\t%%zmm20,\t%%zmm28\n\t"       // x1.y0
			"vpmadd231d\t%%zmm13,\t%%zmm21,\t%%zmm28\n\t"
			"vpmadd231d\t%%zmm14,\t%%zmm22,\t%%zmm28\n\t"
			"vpmadd231d\t%%zmm15,\t%%zmm23,\t%%zmm28\n\t"
			"vpmadd231d\t%%zmm24,\t%%zmm8,\t%%zmm29\n\t"        // x0.y1
			"vpmadd231d\t%%zmm25,\t%%zmm9,\t%%zmm29\n\t"
			"vpmadd231d\t%%zmm26,\t%%zmm10,\t%%zmm29\n\t"
			"vpmadd231d\t%%zmm27,\t%%zmm11,\t%%zmm29\n\t"
			"vpmadd231d\t%%zmm24,\t%%zmm20,\t%%zmm30\n\t"       // x1.y1
			"vpmadd231d\t%%zmm25,\t%%zmm21,\t%%zmm30\n\t"
			"vpmadd231d\t%%zmm26,\t%%zmm22,\t%%zmm30\n\t"
			"vpmadd231d\t%%zmm27,\t%%zmm23,\t%%zmm30\n\t"
			"jl\t1b\n\t"
			
			// Scale the four integer sums, and add them into res[0..3].
			"vbroadcastss\t(%[Y0]),\t%%zmm3\n\t"                // y0->d
			"vbroadcastss\t(%[Y1]),\t%%zmm4\n\t"                // y1->d
			"vbroadcastss\t(%[X0])%{float16%},\t%%zmm5\n\t"     // x0->d
			"vbroadcastss\t(%[X1])%{float16%},\t%%zmm6\n\t"     // x1->d
			"vmulps\t%%zmm3,\t%%zmm5,\t%%zmm8\n\t"              // factor for x0.y0
			"vmulps\t%%zmm3,\t%%zmm6,\t%%zmm9\n\t"              //            x1.y0
			"vmulps\t%%zmm4,\t%%zmm5,\t%%zmm10\n\t"             //            x0.y1
			"vmulps\t%%zmm4,\t%%zmm6,\t%%zmm11\n\t"             //            x1.y1
			"vcvtfxpntdq2ps\t$0,%%zmm7,\t%%zmm12\n\t"           // Convert our ints to floats.
			"vcvtfxpntdq2ps\t$0,%%zmm28,\t%%zmm13\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm29,\t%%zmm14\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm30,\t%%zmm15\n\t"
			"vmovaps\t\t(%[RES]),\t%%zmm16\n\t"                 // Load our states..
			"vmovaps\t\t64(%[RES]),\t%%zmm17\n\t"
			"vmovaps\t\t128(%[RES]),\t%%zmm18\n\t"
			"vmovaps\t\t192(%[RES]),\t%%zmm19\n\t"
			"vfmadd231ps\t%%zmm8,\t%%zmm12,\t%%zmm16\n\t"       // Fused multiply adds.
			"vfmadd231ps\t%%zmm9,\t%%zmm13,\t%%zmm17\n\t"
			"vfmadd231ps\t%%zmm10,\t%%zmm14,\t%%zmm18\n\t"
			"vfmadd231ps\t%%zmm11,\t%%zmm15,\t%%zmm19\n\t"
			"vbroadcastss\t2(%[X0])%{float16%},\t%%zmm20\n\t"    // x0->dmin
			"vbroadcastss\t2(%[X1])%{float16%},\t%%zmm21\n\t"    // x1->dmin
			"vmulps\t%%zmm3,\t%%zmm20,\t%%zmm22\n\t"             // dmin0 * y0->d
			"vmulps\t%%zmm3,\t%%zmm21,\t%%zmm23\n\t"             // dmin1 * y0->d
			"vmulps\t%%zmm4,\t%%zmm20,\t%%zmm24\n\t"             // dmin0 * y1->d
			"vmulps\t%%zmm4,\t%%zmm21,\t%%zmm25\n\t"             // dmin1 * y1->d
			// The min part, spread over the lanes: lane 2k gets (bsums[2k] + bsums[2k+1]) * mins[k].
			"vloadunpackld\t260(%[Y0])%{sint16%},\t%%zmm26\n\t"    // y0->bsums, 16 x int16 as int32.
			"vloadunpackhd\t324(%[Y0])%{sint16%},\t%%zmm26\n\t"
			"vloadunpackld\t260(%[Y1])%{sint16%},\t%%zmm27\n\t"    // y1->bsums.
			"vloadunpackhd\t324(%[Y1])%{sint16%},\t%%zmm27\n\t"
			"vpaddd\t%%zmm26%{cdab%},\t%%zmm26,\t%%zmm26\n\t"       // lane 2k: bsums[2k] + bsums[2k+1].
			"vpaddd\t%%zmm27%{cdab%},\t%%zmm27,\t%%zmm27\n\t"
			"mov\t$0x5555,\t%%r8d\n\t"                              // A mask with the even lanes.
			"kmov\t%%r8d,\t%%k5\n\t"
			"vpxord\t%%zmm28,\t%%zmm28,\t%%zmm28\n\t"               // The odd lanes stay 0.
			"vpxord\t%%zmm29,\t%%zmm29,\t%%zmm29\n\t"
			"vloadunpackld\t8(%[SCALE0])%{uint8%},\t%%zmm28%{%%k5%}\n\t"   // x0: mins[k] in lane 2k.
			"vloadunpackhd\t72(%[SCALE0])%{uint8%},\t%%zmm28%{%%k5%}\n\t"
			"vloadunpackld\t8(%[SCALE1])%{uint8%},\t%%zmm29%{%%k5%}\n\t"   // x1: the same.
			"vloadunpackhd\t72(%[SCALE1])%{uint8%},\t%%zmm29%{%%k5%}\n\t"
			"vpmulld\t%%zmm28,\t%%zmm26,\t%%zmm12\n\t"              // x0.y0
			"vpmulld\t%%zmm29,\t%%zmm26,\t%%zmm13\n\t"              // x1.y0
			"vpmulld\t%%zmm28,\t%%zmm27,\t%%zmm14\n\t"              // x0.y1
			"vpmulld\t%%zmm29,\t%%zmm27,\t%%zmm15\n\t"              // x1.y1
			"vcvtfxpntdq2ps\t$0,%%zmm12,\t%%zmm12\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm13,\t%%zmm13\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm14,\t%%zmm14\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm15,\t%%zmm15\n\t"
			"vfnmadd231ps\t%%zmm22,\t%%zmm12,\t%%zmm16\n\t"         // res -= dmin * y->d * that, in all lanes.
			"vfnmadd231ps\t%%zmm23,\t%%zmm13,\t%%zmm17\n\t"
			"vfnmadd231ps\t%%zmm24,\t%%zmm14,\t%%zmm18\n\t"
			"vfnmadd231ps\t%%zmm25,\t%%zmm15,\t%%zmm19\n\t"
			"vmovaps\t\t%%zmm16,\t(%[RES])\n\t"                 // Save the results.
			"vmovaps\t\t%%zmm17,\t64(%[RES])\n\t"
			"vmovaps\t\t%%zmm18,\t128(%[RES])\n\t"
			"vmovaps\t\t%%zmm19,\t192(%[RES])\n\t"
			:
			: [X0]     "r" (x0),
			  [X1]     "r" (x1),
			  [Y0]     "r" (y0),
			  [Y1]     "r" (y1),
			  [SCALE0] "r" (scale0),
			  [SCALE1] "r" (scale1),
			  [RES]    "r" (res),
			  [MASK]   "m" (lowmask),
			  [BIT5]   "m" (bit5),
			  [M]      "m" (m),
			  [MASK6]  "m" (mask6),
			  [IDXA]   "m" (idxA),
			  [IDXB]   "m" (idxB)
			: "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7",
			  "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15",
			  "zmm16", "zmm17", "zmm18", "zmm19", "zmm20", "zmm21", "zmm22", "zmm23",
			  "zmm24", "zmm25", "zmm26", "zmm27", "zmm28", "zmm29", "zmm30",
			  "k1", "k2", "k3", "k4", "k5", "cc", "ecx", "r8", "r9", "r10", "r11", "r12", "r13", "memory");
}

// Eight dot products of one super-block: two rows of x (x0, x1) times four columns of y.
// res[2*c + r] += x_r . y_c, for r = 0..1 and c = 0..3. The four y blocks are by bytes apart: y_c = y0 + c*by.
// The 64 bytes after res[7] (at 512 bytes from res) are scratch: the unpacked scales and mins of x0 (512) and x1 (528).
// Each pass unpacks 64 values of x0 and x1 once, and uses them for all four columns.
__attribute__((noinline))
void GGML_Q5K_Q8K_BLOCK_FMA_2x4 (const block_q5_K * x0, const block_q5_K * x1,
					       const block_q8_K * y0, size_t by,
					       float32x16_t * res)
{
  static const uint8_t lowmask = 0x0F;
  static const uint8_t bit5 = 0x10;
  static const uint8_t m = 1;
  static const uint8_t mask6 = 0x3F;
  static const int32_t idxA[16] __attribute__((aligned(64))) = { 0, 1, 2, 3,  8, 9, 10, 11,  4, 5, 6, 7,  8, 9, 10, 11 };
  static const int32_t idxB[16] __attribute__((aligned(64))) = { 0, 0, 0, 0,  0, 1, 2, 3,    0, 0, 0, 0,  4, 5, 6, 7 };

  __asm__ __volatile__ (
			// Prefetch the weights only: the four y blocks are reused for every pair of rows.
			"vprefetch0\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L1) "(%[X0])\n\t"
			"vprefetch0\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L1) "+64(%[X0])\n\t"
			"vprefetch0\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L1) "+128(%[X0])\n\t"
			"vprefetch0\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L1) "(%[X1])\n\t"
			"vprefetch0\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L1) "+64(%[X1])\n\t"
			"vprefetch0\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L1) "+128(%[X1])\n\t"
			"vprefetch1\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L2) "(%[X0])\n\t"
			"vprefetch1\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L2) "+64(%[X0])\n\t"
			"vprefetch1\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L2) "+128(%[X0])\n\t"
			"vprefetch1\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L2) "(%[X1])\n\t"
			"vprefetch1\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L2) "+64(%[X1])\n\t"
			"vprefetch1\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L2) "+128(%[X1])\n\t"

			"lea\t48(%[X0]),\t%%r8\n\t"                         // r8:  x0->qs, the packed 4 bit values.
			"lea\t48(%[X1]),\t%%r9\n\t"                         // r9:  x1->qs.
			"lea\t4(%[Y0]),\t%%r10\n\t"                         // r10: y0->qs, the 8 bit values.
			"lea\t(%%r10,%[BY]),\t%%r11\n\t"                    // r11: y1->qs.
			"lea\t(%%r11,%[BY]),\t%%r14\n\t"                    // r14: y2->qs.
			"lea\t(%%r14,%[BY]),\t%%r15\n\t"                    // r15: y3->qs.
			"lea\t512(%[RES]),\t%%r12\n\t"                      // r12: scales of x0 (unpacked below).
			"lea\t528(%[RES]),\t%%r13\n\t"                      // r13: scales of x1.

			// Unpack the 6 bit scales and mins of x0 and x1 (like GGML_PHI_Q5K_SCALES), and store them
			// as bytes at r12 and r13: scales in bytes 0-7, mins in bytes 8-15.
			"vloadunpackld\t4(%[X0])%{uint8%},\t%%zmm5\n\t"     // x0->scales, one byte per lane (lanes 12-15: qh, unused).
			"vloadunpackhd\t68(%[X0])%{uint8%},\t%%zmm5\n\t"
			"vloadunpackld\t4(%[X1])%{uint8%},\t%%zmm6\n\t"     // x1->scales.
			"vloadunpackhd\t68(%[X1])%{uint8%},\t%%zmm6\n\t"
			"vmovdqa32\t%[IDXA],\t%%zmm7\n\t"                   // Where each output byte's low bits come from,
			"vmovdqa32\t%[IDXB],\t%%zmm8\n\t"                   // and where its top two bits come from.
			"vpermd\t%%zmm5,\t%%zmm7,\t%%zmm9\n\t"              // x0: low bits.
			"vpermd\t%%zmm5,\t%%zmm8,\t%%zmm10\n\t"             // x0: top bits.
			"vpermd\t%%zmm6,\t%%zmm7,\t%%zmm11\n\t"             // x1: low bits.
			"vpermd\t%%zmm6,\t%%zmm8,\t%%zmm12\n\t"             // x1: top bits.
			"mov\t$0xF000,\t%%ecx\n\t"                          // Lanes 12-15: mins 4-7.
			"kmov\t%%ecx,\t%%k3\n\t"
			"mov\t$0xF0F0,\t%%ecx\n\t"                          // Lanes 4-7 and 12-15: the values built from two parts.
			"kmov\t%%ecx,\t%%k4\n\t"
			"vpbroadcastd\t%[MASK]%{uint8%},\t%%zmm13\n\t"      // 0x0F
			"vpbroadcastd\t%[MASK6]%{uint8%},\t%%zmm14\n\t"     // 0x3F
			"vpsrld\t$4,\t%%zmm9,\t%%zmm9%{%%k3%}\n\t"          // mins 4-7 take the high nibble.
			"vpsrld\t$4,\t%%zmm11,\t%%zmm11%{%%k3%}\n\t"
			"vpsrld\t$6,\t%%zmm10,\t%%zmm10\n\t"                // The top two bits of the other byte..
			"vpsrld\t$6,\t%%zmm12,\t%%zmm12\n\t"
			"vpslld\t$4,\t%%zmm10,\t%%zmm10\n\t"                // ..become bits 4 and 5.
			"vpslld\t$4,\t%%zmm12,\t%%zmm12\n\t"
			"vpandd\t%%zmm14,\t%%zmm9,\t%%zmm15\n\t"            // All lanes: the low 6 bits (right for lanes 0-3, 8-11).
			"vpandd\t%%zmm14,\t%%zmm11,\t%%zmm16\n\t"
			"vpandd\t%%zmm13,\t%%zmm9,\t%%zmm15%{%%k4%}\n\t"    // Lanes 4-7, 12-15: the low 4 bits..
			"vpandd\t%%zmm13,\t%%zmm11,\t%%zmm16%{%%k4%}\n\t"
			"vpord\t%%zmm10,\t%%zmm15,\t%%zmm15%{%%k4%}\n\t"    // ..plus the top two.
			"vpord\t%%zmm12,\t%%zmm16,\t%%zmm16%{%%k4%}\n\t"
			"vmovdqa32\t%%zmm15%{uint8%},\t(%%r12)\n\t"         // Store as 16 bytes.
			"vmovdqa32\t%%zmm16%{uint8%},\t(%%r13)\n\t"
			"mov\t$0,\t%%ecx\n\t"                               // Our loop counter.

			"vpbroadcastd\t%[MASK]%{uint8%},\t%%zmm0\n\t"       // Load our mask.
			"vpbroadcastd\t%[BIT5]%{uint8%},\t%%zmm1\n\t"       // Load the bit we want to add (conditionally).
			"vpbroadcastd\t%[M]%{uint8%},\t%%zmm2\n\t"          // Select which bit we want to test for. Start with bit 1.
			"vmovdqa32\t16(%[X0])%{uint8%},\t%%zmm3\n\t"        // x0->qh: 16 sets of 8 packed single bits.
			"vmovdqa32\t32(%[X0])%{uint8%},\t%%zmm4\n\t"        // x0->qh: the next 16 sets.
			"vmovdqa32\t16(%[X1])%{uint8%},\t%%zmm16\n\t"       // x1->qh.
			"vmovdqa32\t32(%[X1])%{uint8%},\t%%zmm17\n\t"
			"vpxord\t%%zmm24,\t%%zmm24,\t%%zmm24\n\t"           // Empty our eight results: x0.y0,
			"vpxord\t%%zmm25,\t%%zmm25,\t%%zmm25\n\t"           //                          x1.y0,
			"vpxord\t%%zmm26,\t%%zmm26,\t%%zmm26\n\t"           //                          x0.y1,
			"vpxord\t%%zmm27,\t%%zmm27,\t%%zmm27\n\t"           //                          x1.y1,
			"vpxord\t%%zmm28,\t%%zmm28,\t%%zmm28\n\t"           //                          x0.y2,
			"vpxord\t%%zmm29,\t%%zmm29,\t%%zmm29\n\t"           //                          x1.y2,
			"vpxord\t%%zmm30,\t%%zmm30,\t%%zmm30\n\t"           //                          x0.y3,
			"vpxord\t%%zmm7,\t%%zmm7,\t%%zmm7\n\t"           //                          x1.y3.

			"1:\n\t"                                            // One pass: 64 values of x0 and x1, times 64 values of y0-y3.
			"inc\t%%ecx\n\t"

			// Unpack x0 into zmm8-zmm11 and x1 into zmm20-zmm23. Low nibbles first (values 0-31).
			"vptestmd\t%%zmm3,\t%%zmm2,\t%%k1\n\t"              // Is our selected bit set?
			"vptestmd\t%%zmm4,\t%%zmm2,\t%%k2\n\t"
			"vptestmd\t%%zmm16,\t%%zmm2,\t%%k3\n\t"
			"vptestmd\t%%zmm17,\t%%zmm2,\t%%k4\n\t"
			"vmovdqa32\t(%%r8)%{uint8%},\t%%zmm5\n\t"           // 16 bytes of x0, each holding two 4 bit values.
			"vmovdqa32\t16(%%r8)%{uint8%},\t%%zmm6\n\t"
			"vmovdqa32\t(%%r9)%{uint8%},\t%%zmm18\n\t"          // The same for x1.
			"vmovdqa32\t16(%%r9)%{uint8%},\t%%zmm19\n\t"
			"vpslld\t$1,\t%%zmm2,\t%%zmm2\n\t"                  // Select the next bit to test for.
			"vpandd\t%%zmm0,\t%%zmm5,\t%%zmm8\n\t"              // The low four bits.
			"vpandd\t%%zmm0,\t%%zmm6,\t%%zmm9\n\t"
			"vpandd\t%%zmm0,\t%%zmm18,\t%%zmm20\n\t"
			"vpandd\t%%zmm0,\t%%zmm19,\t%%zmm21\n\t"
			"vpord\t%%zmm1,\t%%zmm8,\t%%zmm8%{%%k1%}\n\t"       // Turn on bit 5 where the test passed.
			"vpord\t%%zmm1,\t%%zmm9,\t%%zmm9%{%%k2%}\n\t"
			"vpord\t%%zmm1,\t%%zmm20,\t%%zmm20%{%%k3%}\n\t"
			"vpord\t%%zmm1,\t%%zmm21,\t%%zmm21%{%%k4%}\n\t"
			// High nibbles (values 32-63).
			"vptestmd\t%%zmm3,\t%%zmm2,\t%%k1\n\t"
			"vptestmd\t%%zmm4,\t%%zmm2,\t%%k2\n\t"
			"vptestmd\t%%zmm16,\t%%zmm2,\t%%k3\n\t"
			"vptestmd\t%%zmm17,\t%%zmm2,\t%%k4\n\t"
			"vpsrld\t$4,\t%%zmm5,\t%%zmm10\n\t"                 // The high four bits.
			"vpsrld\t$4,\t%%zmm6,\t%%zmm11\n\t"
			"vpsrld\t$4,\t%%zmm18,\t%%zmm22\n\t"
			"vpsrld\t$4,\t%%zmm19,\t%%zmm23\n\t"
			"vpslld\t$1,\t%%zmm2,\t%%zmm2\n\t"                  // Select the next bit to test for.
			"vpord\t%%zmm1,\t%%zmm10,\t%%zmm10%{%%k1%}\n\t"
			"vpord\t%%zmm1,\t%%zmm11,\t%%zmm11%{%%k2%}\n\t"
			"vpord\t%%zmm1,\t%%zmm22,\t%%zmm22%{%%k3%}\n\t"
			"vpord\t%%zmm1,\t%%zmm23,\t%%zmm23%{%%k4%}\n\t"

			// Scale the unpacked values once, so all four y vectors can use them.
			"vpbroadcastd\t(%%r12)%{uint8%},\t%%zmm5\n\t"       // x0: scale for values 0-31,
			"vpbroadcastd\t1(%%r12)%{uint8%},\t%%zmm6\n\t"      //     and for values 32-63.
			"vpbroadcastd\t(%%r13)%{uint8%},\t%%zmm18\n\t"      // x1: the same.
			"vpbroadcastd\t1(%%r13)%{uint8%},\t%%zmm19\n\t"
			"vpmulld\t%%zmm5,\t%%zmm8,\t%%zmm8\n\t"
			"vpmulld\t%%zmm5,\t%%zmm9,\t%%zmm9\n\t"
			"vpmulld\t%%zmm6,\t%%zmm10,\t%%zmm10\n\t"
			"vpmulld\t%%zmm6,\t%%zmm11,\t%%zmm11\n\t"
			"vpmulld\t%%zmm18,\t%%zmm20,\t%%zmm20\n\t"
			"vpmulld\t%%zmm18,\t%%zmm21,\t%%zmm21\n\t"
			"vpmulld\t%%zmm19,\t%%zmm22,\t%%zmm22\n\t"
			"vpmulld\t%%zmm19,\t%%zmm23,\t%%zmm23\n\t"

			// y0 into zmm12-zmm15, then eight multiply-adds.
			"vloadunpackld\t(%%r10)%{sint8%},\t%%zmm12\n\t"
			"vloadunpackhd\t64(%%r10)%{sint8%},\t%%zmm12\n\t"
			"vloadunpackld\t16(%%r10)%{sint8%},\t%%zmm13\n\t"
			"vloadunpackhd\t80(%%r10)%{sint8%},\t%%zmm13\n\t"
			"vloadunpackld\t32(%%r10)%{sint8%},\t%%zmm14\n\t"
			"vloadunpackhd\t96(%%r10)%{sint8%},\t%%zmm14\n\t"
			"vloadunpackld\t48(%%r10)%{sint8%},\t%%zmm15\n\t"
			"vloadunpackhd\t112(%%r10)%{sint8%},\t%%zmm15\n\t"
			"vpmadd231d\t%%zmm12,\t%%zmm8,\t%%zmm24\n\t"        // x0.y0
			"vpmadd231d\t%%zmm13,\t%%zmm9,\t%%zmm24\n\t"
			"vpmadd231d\t%%zmm14,\t%%zmm10,\t%%zmm24\n\t"
			"vpmadd231d\t%%zmm15,\t%%zmm11,\t%%zmm24\n\t"
			"vpmadd231d\t%%zmm12,\t%%zmm20,\t%%zmm25\n\t"       // x1.y0
			"vpmadd231d\t%%zmm13,\t%%zmm21,\t%%zmm25\n\t"
			"vpmadd231d\t%%zmm14,\t%%zmm22,\t%%zmm25\n\t"
			"vpmadd231d\t%%zmm15,\t%%zmm23,\t%%zmm25\n\t"
			
			// y1 into zmm5, zmm6, zmm18, zmm19 (free again after the scaling), so its loads need not
			// wait for the multiply-adds above.
			"vloadunpackld\t(%%r11)%{sint8%},\t%%zmm5\n\t"
			"vloadunpackhd\t64(%%r11)%{sint8%},\t%%zmm5\n\t"
			"vloadunpackld\t16(%%r11)%{sint8%},\t%%zmm6\n\t"
			"vloadunpackhd\t80(%%r11)%{sint8%},\t%%zmm6\n\t"
			"vloadunpackld\t32(%%r11)%{sint8%},\t%%zmm18\n\t"
			"vloadunpackhd\t96(%%r11)%{sint8%},\t%%zmm18\n\t"
			"vloadunpackld\t48(%%r11)%{sint8%},\t%%zmm19\n\t"
			"vloadunpackhd\t112(%%r11)%{sint8%},\t%%zmm19\n\t"
			"vpmadd231d\t%%zmm5,\t%%zmm8,\t%%zmm26\n\t"         // x0.y1
			"vpmadd231d\t%%zmm6,\t%%zmm9,\t%%zmm26\n\t"
			"vpmadd231d\t%%zmm18,\t%%zmm10,\t%%zmm26\n\t"
			"vpmadd231d\t%%zmm19,\t%%zmm11,\t%%zmm26\n\t"
			"vpmadd231d\t%%zmm5,\t%%zmm20,\t%%zmm27\n\t"        // x1.y1
			"vpmadd231d\t%%zmm6,\t%%zmm21,\t%%zmm27\n\t"
			"vpmadd231d\t%%zmm18,\t%%zmm22,\t%%zmm27\n\t"
			"vpmadd231d\t%%zmm19,\t%%zmm23,\t%%zmm27\n\t"
			
			// y2 into zmm12-zmm15.
			"vloadunpackld\t(%%r14)%{sint8%},\t%%zmm12\n\t"
			"vloadunpackhd\t64(%%r14)%{sint8%},\t%%zmm12\n\t"
			"vloadunpackld\t16(%%r14)%{sint8%},\t%%zmm13\n\t"
			"vloadunpackhd\t80(%%r14)%{sint8%},\t%%zmm13\n\t"
			"vloadunpackld\t32(%%r14)%{sint8%},\t%%zmm14\n\t"
			"vloadunpackhd\t96(%%r14)%{sint8%},\t%%zmm14\n\t"
			"vloadunpackld\t48(%%r14)%{sint8%},\t%%zmm15\n\t"
			"vloadunpackhd\t112(%%r14)%{sint8%},\t%%zmm15\n\t"
			"vpmadd231d\t%%zmm12,\t%%zmm8,\t%%zmm28\n\t"        // x0.y2
			"vpmadd231d\t%%zmm13,\t%%zmm9,\t%%zmm28\n\t"
			"vpmadd231d\t%%zmm14,\t%%zmm10,\t%%zmm28\n\t"
			"vpmadd231d\t%%zmm15,\t%%zmm11,\t%%zmm28\n\t"
			"vpmadd231d\t%%zmm12,\t%%zmm20,\t%%zmm29\n\t"       // x1.y2
			"vpmadd231d\t%%zmm13,\t%%zmm21,\t%%zmm29\n\t"
			"vpmadd231d\t%%zmm14,\t%%zmm22,\t%%zmm29\n\t"
			"vpmadd231d\t%%zmm15,\t%%zmm23,\t%%zmm29\n\t"
			
			// y3 into zmm5, zmm6, zmm18, zmm19.
			"vloadunpackld\t(%%r15)%{sint8%},\t%%zmm5\n\t"
			"vloadunpackhd\t64(%%r15)%{sint8%},\t%%zmm5\n\t"
			"vloadunpackld\t16(%%r15)%{sint8%},\t%%zmm6\n\t"
			"vloadunpackhd\t80(%%r15)%{sint8%},\t%%zmm6\n\t"
			"vloadunpackld\t32(%%r15)%{sint8%},\t%%zmm18\n\t"
			"vloadunpackhd\t96(%%r15)%{sint8%},\t%%zmm18\n\t"
			"vloadunpackld\t48(%%r15)%{sint8%},\t%%zmm19\n\t"
			"vloadunpackhd\t112(%%r15)%{sint8%},\t%%zmm19\n\t"
			
			"add\t$32,\t%%r8\n\t"                               // Move on, while the loads complete.
			"add\t$32,\t%%r9\n\t"
			"add\t$64,\t%%r10\n\t"
			"add\t$64,\t%%r11\n\t"
			"add\t$64,\t%%r14\n\t"
			"add\t$64,\t%%r15\n\t"
			"add\t$2,\t%%r12\n\t"
			"add\t$2,\t%%r13\n\t"
			"cmp\t$4,\t%%ecx\n\t"                               // See if this is our last run-through.
			
			"vpmadd231d\t%%zmm5,\t%%zmm20,\t%%zmm7\n\t"        // x1.y3
			"vpmadd231d\t%%zmm6,\t%%zmm21,\t%%zmm7\n\t"
			"vpmadd231d\t%%zmm18,\t%%zmm22,\t%%zmm7\n\t"
			"vpmadd231d\t%%zmm19,\t%%zmm23,\t%%zmm7\n\t"
			"vpmadd231d\t%%zmm5,\t%%zmm8,\t%%zmm30\n\t"         // x0.y3
			"vpmadd231d\t%%zmm6,\t%%zmm9,\t%%zmm30\n\t"
			"vpmadd231d\t%%zmm18,\t%%zmm10,\t%%zmm30\n\t"
			"vpmadd231d\t%%zmm19,\t%%zmm11,\t%%zmm30\n\t"
			"jl\t1b\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm7,\t%%zmm17\n\t"           // x1.y3 as floats now: zmm7 is reused below.
			
			// After the loop, r10, r11, r14, r15 point 260 bytes into y0..y3: at their bsums.
			// So y_c->d is at -260(r), and y_c->bsums at (r).
			"vbroadcastss\t(%[X0])%{float16%},\t%%zmm5\n\t"     // x0->d
			"vbroadcastss\t(%[X1])%{float16%},\t%%zmm6\n\t"     // x1->d
			"vbroadcastss\t2(%[X0])%{float16%},\t%%zmm20\n\t"   // x0->dmin
			"vbroadcastss\t2(%[X1])%{float16%},\t%%zmm21\n\t"   // x1->dmin
			"mov\t$0x5555,\t%%ecx\n\t"                          // A mask with the even lanes.
			"kmov\t%%ecx,\t%%k1\n\t"
			"vpxord\t%%zmm18,\t%%zmm18,\t%%zmm18\n\t"           // The odd lanes stay 0.
			"vpxord\t%%zmm19,\t%%zmm19,\t%%zmm19\n\t"
			"vloadunpackld\t520(%[RES])%{uint8%},\t%%zmm18%{%%k1%}\n\t"   // x0: mins[k] in lane 2k.
			"vloadunpackhd\t584(%[RES])%{uint8%},\t%%zmm18%{%%k1%}\n\t"
			"vloadunpackld\t536(%[RES])%{uint8%},\t%%zmm19%{%%k1%}\n\t"   // x1: the same.
			"vloadunpackhd\t600(%[RES])%{uint8%},\t%%zmm19%{%%k1%}\n\t"
			
			// Column 0: res[0] (x0.y0) and res[1] (x1.y0).
			"vbroadcastss\t-260(%%r10),\t%%zmm7\n\t"            // y0->d
			"vmulps\t%%zmm7,\t%%zmm5,\t%%zmm8\n\t"              // x0->d * y->d
			"vmulps\t%%zmm7,\t%%zmm6,\t%%zmm9\n\t"              // x1->d * y->d
			"vmulps\t%%zmm7,\t%%zmm20,\t%%zmm14\n\t"            // x0->dmin * y->d
			"vmulps\t%%zmm7,\t%%zmm21,\t%%zmm15\n\t"            // x1->dmin * y->d
			"vcvtfxpntdq2ps\t$0,%%zmm24,\t%%zmm10\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm25,\t%%zmm11\n\t"
			"vmovaps\t(%[RES]),\t%%zmm12\n\t"
			"vmovaps\t64(%[RES]),\t%%zmm13\n\t"
			"vfmadd231ps\t%%zmm8,\t%%zmm10,\t%%zmm12\n\t"
			"vfmadd231ps\t%%zmm9,\t%%zmm11,\t%%zmm13\n\t"
			"vloadunpackld\t(%%r10)%{sint16%},\t%%zmm16\n\t"    // y0->bsums, 16 x int16 as int32.
			"vloadunpackhd\t64(%%r10)%{sint16%},\t%%zmm16\n\t"
			"vpaddd\t%%zmm16%{cdab%},\t%%zmm16,\t%%zmm16\n\t"   // lane 2k: bsums[2k] + bsums[2k+1].
			"vpmulld\t%%zmm18,\t%%zmm16,\t%%zmm10\n\t"
			"vpmulld\t%%zmm19,\t%%zmm16,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm10,\t%%zmm10\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm11,\t%%zmm11\n\t"
			"vfnmadd231ps\t%%zmm14,\t%%zmm10,\t%%zmm12\n\t"     // res -= dmin * y->d * that, in all lanes.
			"vfnmadd231ps\t%%zmm15,\t%%zmm11,\t%%zmm13\n\t"
			"vmovaps\t%%zmm12,\t(%[RES])\n\t"
			"vmovaps\t%%zmm13,\t64(%[RES])\n\t"
			
			// Column 1: res[2] and res[3].
			"vbroadcastss\t-260(%%r11),\t%%zmm7\n\t"
			"vmulps\t%%zmm7,\t%%zmm5,\t%%zmm8\n\t"
			"vmulps\t%%zmm7,\t%%zmm6,\t%%zmm9\n\t"
			"vmulps\t%%zmm7,\t%%zmm20,\t%%zmm14\n\t"
			"vmulps\t%%zmm7,\t%%zmm21,\t%%zmm15\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm26,\t%%zmm10\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm27,\t%%zmm11\n\t"
			"vmovaps\t128(%[RES]),\t%%zmm12\n\t"
			"vmovaps\t192(%[RES]),\t%%zmm13\n\t"
			"vfmadd231ps\t%%zmm8,\t%%zmm10,\t%%zmm12\n\t"
			"vfmadd231ps\t%%zmm9,\t%%zmm11,\t%%zmm13\n\t"
			"vloadunpackld\t(%%r11)%{sint16%},\t%%zmm16\n\t"
			"vloadunpackhd\t64(%%r11)%{sint16%},\t%%zmm16\n\t"
			"vpaddd\t%%zmm16%{cdab%},\t%%zmm16,\t%%zmm16\n\t"
			"vpmulld\t%%zmm18,\t%%zmm16,\t%%zmm10\n\t"
			"vpmulld\t%%zmm19,\t%%zmm16,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm10,\t%%zmm10\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm11,\t%%zmm11\n\t"
			"vfnmadd231ps\t%%zmm14,\t%%zmm10,\t%%zmm12\n\t"
			"vfnmadd231ps\t%%zmm15,\t%%zmm11,\t%%zmm13\n\t"
			"vmovaps\t%%zmm12,\t128(%[RES])\n\t"
			"vmovaps\t%%zmm13,\t192(%[RES])\n\t"
			
			// Column 2: res[4] and res[5].
			"vbroadcastss\t-260(%%r14),\t%%zmm7\n\t"
			"vmulps\t%%zmm7,\t%%zmm5,\t%%zmm8\n\t"
			"vmulps\t%%zmm7,\t%%zmm6,\t%%zmm9\n\t"
			"vmulps\t%%zmm7,\t%%zmm20,\t%%zmm14\n\t"
			"vmulps\t%%zmm7,\t%%zmm21,\t%%zmm15\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm28,\t%%zmm10\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm29,\t%%zmm11\n\t"
			"vmovaps\t256(%[RES]),\t%%zmm12\n\t"
			"vmovaps\t320(%[RES]),\t%%zmm13\n\t"
			"vfmadd231ps\t%%zmm8,\t%%zmm10,\t%%zmm12\n\t"
			"vfmadd231ps\t%%zmm9,\t%%zmm11,\t%%zmm13\n\t"
			"vloadunpackld\t(%%r14)%{sint16%},\t%%zmm16\n\t"
			"vloadunpackhd\t64(%%r14)%{sint16%},\t%%zmm16\n\t"
			"vpaddd\t%%zmm16%{cdab%},\t%%zmm16,\t%%zmm16\n\t"
			"vpmulld\t%%zmm18,\t%%zmm16,\t%%zmm10\n\t"
			"vpmulld\t%%zmm19,\t%%zmm16,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm10,\t%%zmm10\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm11,\t%%zmm11\n\t"
			"vfnmadd231ps\t%%zmm14,\t%%zmm10,\t%%zmm12\n\t"
			"vfnmadd231ps\t%%zmm15,\t%%zmm11,\t%%zmm13\n\t"
			"vmovaps\t%%zmm12,\t256(%[RES])\n\t"
			"vmovaps\t%%zmm13,\t320(%[RES])\n\t"
			
			// Column 3: res[6] and res[7].
			"vbroadcastss\t-260(%%r15),\t%%zmm7\n\t"
			"vmulps\t%%zmm7,\t%%zmm5,\t%%zmm8\n\t"
			"vmulps\t%%zmm7,\t%%zmm6,\t%%zmm9\n\t"
			"vmulps\t%%zmm7,\t%%zmm20,\t%%zmm14\n\t"
			"vmulps\t%%zmm7,\t%%zmm21,\t%%zmm15\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm30,\t%%zmm10\n\t"
			"vmovaps\t384(%[RES]),\t%%zmm12\n\t"
			"vmovaps\t448(%[RES]),\t%%zmm13\n\t"
			"vfmadd231ps\t%%zmm8,\t%%zmm10,\t%%zmm12\n\t"
			"vfmadd231ps\t%%zmm9,\t%%zmm17,\t%%zmm13\n\t"
			"vloadunpackld\t(%%r15)%{sint16%},\t%%zmm16\n\t"
			"vloadunpackhd\t64(%%r15)%{sint16%},\t%%zmm16\n\t"
			"vpaddd\t%%zmm16%{cdab%},\t%%zmm16,\t%%zmm16\n\t"
			"vpmulld\t%%zmm18,\t%%zmm16,\t%%zmm10\n\t"
			"vpmulld\t%%zmm19,\t%%zmm16,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm10,\t%%zmm10\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm11,\t%%zmm11\n\t"
			"vfnmadd231ps\t%%zmm14,\t%%zmm10,\t%%zmm12\n\t"
			"vfnmadd231ps\t%%zmm15,\t%%zmm11,\t%%zmm13\n\t"
			"vmovaps\t%%zmm12,\t384(%[RES])\n\t"
			"vmovaps\t%%zmm13,\t448(%[RES])\n\t"
			:
			: [X0]     "r" (x0),
			  [X1]     "r" (x1),
			  [Y0]     "r" (y0),
			  [BY]     "r" (by),
			  [RES]    "r" (res),
			  [MASK]   "m" (lowmask),
			  [BIT5]   "m" (bit5),
			  [M]      "m" (m),
			  [MASK6]  "m" (mask6),
			  [IDXA]   "m" (idxA),
			  [IDXB]   "m" (idxB)
			: "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7",
			  "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15",
			  "zmm16", "zmm17", "zmm18", "zmm19", "zmm20", "zmm21", "zmm22", "zmm23",
			  "zmm24", "zmm25", "zmm26", "zmm27", "zmm28", "zmm29", "zmm30", "zmm31",
			  "k1", "k2", "k3", "k4", "cc", "ecx", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15", "memory");
}


inline static void GGML_PHI_Q5K_SCALES(const uint8_t *, uint32_t[]);

// 2 rows of x times 4 columns of y: s[c*bs + r] = x_r . y_c, for r = 0..1 and c = 0..3.
// Called from ggml_compute_forward_mul_mat_one_chunk() in ggml-cpu.c, for Q5_K weights.
void ggml_vec_dot_q5_K_q8_K_2x4(int n, float * restrict s, size_t bs, const void * restrict vx, size_t bx, const void * restrict vy, size_t by);
void ggml_vec_dot_q5_K_q8_K_2x4(int n, float * restrict s, size_t bs, const void * restrict vx, size_t bx, const void * restrict vy, size_t by)
{
  const block_q5_K * restrict x0 = vx;
  const block_q5_K * restrict x1 = (const block_q5_K *) ((const uint8_t *) vx + bx);
  const block_q8_K * restrict y0 = vy;                // y1..y3 are by, 2*by and 3*by bytes further on.
  
  const int nb = n / QK_K;
  
  // res[2*c + r] = x_r . y_c. The assembly uses the 64 bytes right after them as scratch.
  struct {
    float32x16_t sums[8];
    int32_t      scratch[16];
  } acc __attribute__((aligned(64)));
  
  for (int k = 0; k < 8; ++k) GGML_F32x16_VEC_ZERO(&acc.sums[k]);
  
  for (int i = 0; i < nb; ++i) {
    GGML_Q5K_Q8K_BLOCK_FMA_2x4(&x0[i], &x1[i], &y0[i], by, acc.sums);
  }
  
  for (int c = 0; c < 4; ++c) {
    for (int r = 0; r < 2; ++r) {
      float sum = 0.0f;
      for (int l = 0; l < GGML_F32_EPR; ++l) sum += ((float *) &acc.sums[2*c + r])[l];
      s[c*bs + r] = sum;
    }
  }
  
#if defined(GGML_PHI_CHECK_2X4)
  {   // Build with -DGGML_PHI_CHECK_2X4 to compare with two 2x2 calls: the results must be bit-identical.
    static int reported = 0;
    float ref[8];
    ggml_vec_dot_q5_K_q8_K_2x2(n, ref,     2, vx, bx, vy,                                  by);
    ggml_vec_dot_q5_K_q8_K_2x2(n, ref + 4, 2, vx, bx, (const uint8_t *) vy + 2 * by, by);
    for (int c = 0; c < 4; ++c) {
      for (int r = 0; r < 2; ++r) {
	if (memcmp(&s[c*bs + r], &ref[2*c + r], sizeof(float)) != 0 && reported < 10) {
	  float one;

	  ggml_vec_dot_q5_K_q8_K(n, &one, 0, (const uint8_t *) vx + r * bx, 0, (const uint8_t *) vy + c * by, 0, 1);
	  const block_q5_K * xx = (const block_q5_K *) ((const uint8_t *) vx + r * bx);
	  const block_q8_K * yy = (const block_q8_K *) ((const uint8_t *) vy + c * by);
	  float minpart = 0.0f;
	  for (int i = 0; i < n / QK_K; ++i) {
	    uint32_t u[4];
	    GGML_PHI_Q5K_SCALES(xx[i].scales, u);
	    const uint8_t * mins = (const uint8_t *) &u[2];
	    int sumi = 0;
	    for (int k = 0; k < 8; ++k) sumi += (yy[i].bsums[2*k] + yy[i].bsums[2*k+1]) * mins[k];
	    minpart += ggml_fp16_to_fp32(xx[i].dmin) * yy[i].d * sumi;
	  }
	  reported++;
	  volatile float again = 0.0f;
	  for (int l = 0; l < 16; ++l) again += ((volatile float *) &acc.sums[2*c + r])[l];
	  unsigned badblocks = 0;
	  const block_q5_K * bx0 = (const block_q5_K *) vx;
	  const block_q5_K * bx1 = (const block_q5_K *) ((const uint8_t *) vx + bx);
	  const block_q8_K * by0 = (const block_q8_K *) vy;
	  for (int i = 0; i < n / QK_K && i < 32; ++i) {
	    struct { float32x16_t sums[8]; int32_t scratch[16]; } a1 __attribute__((aligned(64)));
	    for (int k = 0; k < 8; ++k) GGML_F32x16_VEC_ZERO(&a1.sums[k]);
	    GGML_Q5K_Q8K_BLOCK_FMA_2x4(&bx0[i], &bx1[i], &by0[i], by, a1.sums);
	    float blk = 0.0f, want1;
	    for (int l = 0; l < 16; ++l) blk += ((float *) &a1.sums[2*c + r])[l];
	    ggml_vec_dot_q5_K_q8_K(QK_K, &want1, 0, &xx[i], 0, &yy[i], 0, 1);
	    if (memcmp(&blk, &want1, sizeof blk) != 0) badblocks |= 1u << i;
	  }
	  unsigned samedata = 0, control = 0;
	  for (int i = 0; i < n / QK_K && i < 32; ++i) {
	    struct { float32x16_t sums[8]; int32_t scratch[16]; } a2 __attribute__((aligned(64)));
	    for (int k = 0; k < 8; ++k) GGML_F32x16_VEC_ZERO(&a2.sums[k]);
	    GGML_Q5K_Q8K_BLOCK_FMA_2x4(&bx0[i], &bx1[i], &by0[i], 0, a2.sums);   // by = 0: all four columns are y0
	    if (memcmp(&a2.sums[7], &a2.sums[1], sizeof a2.sums[1]) != 0) samedata |= 1u << i;   // x1.y3 against x1.y0
	    if (memcmp(&a2.sums[6], &a2.sums[0], sizeof a2.sums[0]) != 0) control  |= 1u << i;   // x0.y3 against x0.y0
	  }
	  fprintf(stderr, "2x4 check: n=%d column %d row %d: bad blocks 0x%x, with by=0: x1 differs 0x%x, x0 differs 0x%x\n",
		  n, c, r, badblocks, samedata, control);
	}
      }
    }
  }
#endif
}
  
// Unpack the 6 bit scales and mins of one block_q5_K, exactly as the 1x1 path does.
inline static void GGML_PHI_Q5K_SCALES(const uint8_t * packed, uint32_t utmp[4])
{
  const uint32_t kmask1 = 0x3f3f3f3f;
  const uint32_t kmask2 = 0x0f0f0f0f;
  const uint32_t kmask3 = 0x03030303;

  memcpy(utmp, packed, 12);
  utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
  const uint32_t uaux = utmp[1] & kmask1;
  utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
  utmp[2] = uaux;
  utmp[0] &= kmask1;
}

// A function for getting the dot product of two vectors, one of 5 bit resolution, and one of 8.
// Used during inference, if your model prints "llama_model_loader: - type q5_K:  XXX tensors", and XXX is not zero. :)
void ggml_vec_dot_q5_K_q8_K(int n, float * restrict s, size_t bs, const void * restrict vx, size_t bx, const void * restrict vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    /* Interpret X and Y as vectors. */
    const block_q5_K * restrict x = vx;
    const block_q8_K * restrict y = vy;

    /* The number of blocks we will process this in. */
    const int nb = n / QK_K;

    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;

    uint32_t utmp[4];

    const uint8_t * scales = (const uint8_t*)&utmp[0];

    float32x16_t sums;

    // Clear sums.
    GGML_F32x16_VEC_ZERO(&sums);

    float sumf = 0;

    if (nrc == 2) {
      ggml_vec_dot_q5_K_q8_K_2x2(n, s, bs, vx, bx, vy, by);
      return;
    }

    for (int i = 0; i < nb; ++i) {

        // Extract scales and mins..
        memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

	// Unpack, multiply, scale, and accumulate this block, in one go.
	GGML_Q5K_Q8K_BLOCK_FMA(&x[i], &y[i], scales, &sums);

    }

    for (int l = 0; l < GGML_F32_EPR; ++l) sumf += ((float *)&sums)[l];
    *s = sumf;
}

// The 1a kernel: like GGML_Q5K_Q8K_BLOCK_FMA, with the 8 bit values of y taken from yq, a 64 byte aligned
// copy of y->qs (packed by ggml_knc_pack_q8_K_qs_1). The multiplies read y straight from memory, and the
// products of each group of 32 values are summed before they are scaled: 24 vector instructions per 64
// values instead of 34. Integer sums, so the results are bit-identical to GGML_Q5K_Q8K_BLOCK_FMA.
// Used for one column at a time (token generation): y is the same for every row.
__attribute__((noinline))
void GGML_Q5K_Q8K_BLOCK_FMA_1A (const block_q5_K * x, const block_q8_K * y, const uint8_t * yq, const uint8_t * scale, float32x16_t * res)
{
  static const uint8_t lowmask = 0x0F;
  static const uint8_t bit5 = 0x10;
  static const uint8_t m = 1;

  __asm__ __volatile__ (
			// Prefetch the weights only: yq is the same for every row, it stays in the L1 cache.
			"vprefetch0\t" Q5K_PF2_L1 "(%[X])\n\t"
			"vprefetch0\t" Q5K_PF2_L1 "+64(%[X])\n\t"
			"vprefetch0\t" Q5K_PF2_L1 "+128(%[X])\n\t"
			"vprefetch1\t" Q5K_PF1_L2 "(%[X])\n\t"
			"vprefetch1\t" Q5K_PF1_L2 "+64(%[X])\n\t"
			"vprefetch1\t" Q5K_PF1_L2 "+128(%[X])\n\t"
			"lea\t48(%[X]),\t%%r8\n\t"                          // r8:  x->qs, the packed 4 bit values.
			"mov\t%[SCALE],\t%%r9\n\t"                          // r9:  the unpacked scales.
			"mov\t%[YQ],\t%%r11\n\t"                            // r11: the aligned copy of y->qs.
			"mov\t$0,\t%%ecx\n\t"
			"vpbroadcastd\t%[MASK]%{uint8%},\t%%zmm0\n\t"       // The low nibble mask.
			"vpbroadcastd\t%[BIT5]%{uint8%},\t%%zmm1\n\t"       // The 5th bit.
			"vpbroadcastd\t%[M]%{uint8%},\t%%zmm2\n\t"          // The qh bit to test for. Start with bit 1.
			"vmovdqa32\t16(%[X])%{uint8%},\t%%zmm3\n\t"         // x->qh, bytes 0-15.
			"vmovdqa32\t32(%[X])%{uint8%},\t%%zmm4\n\t"         // x->qh, bytes 16-31.
			"vpxord\t%%zmm7,\t%%zmm7,\t%%zmm7\n\t"              // The integer sum.

			"1:\n\t"                                            // One pass: 64 values of x times 64 values of y.
			"inc\t%%ecx\n\t"
			"vptestmd\t%%zmm3,\t%%zmm2,\t%%k1\n\t"
			"vptestmd\t%%zmm4,\t%%zmm2,\t%%k2\n\t"
			"vmovdqa32\t(%%r8)%{uint8%},\t%%zmm5\n\t"
			"vmovdqa32\t16(%%r8)%{uint8%},\t%%zmm6\n\t"
			"vpslld\t$1,\t%%zmm2,\t%%zmm2\n\t"
			"vpandd\t%%zmm0,\t%%zmm5,\t%%zmm8\n\t"              // zmm8, zmm9: values 0-31 (low nibbles).
			"vpandd\t%%zmm0,\t%%zmm6,\t%%zmm9\n\t"
			"vpord\t%%zmm1,\t%%zmm8,\t%%zmm8%{%%k1%}\n\t"
			"vpord\t%%zmm1,\t%%zmm9,\t%%zmm9%{%%k2%}\n\t"
			"vptestmd\t%%zmm3,\t%%zmm2,\t%%k1\n\t"
			"vptestmd\t%%zmm4,\t%%zmm2,\t%%k2\n\t"
			"vpsrld\t$4,\t%%zmm5,\t%%zmm10\n\t"                 // zmm10, zmm11: values 32-63 (high nibbles).
			"vpsrld\t$4,\t%%zmm6,\t%%zmm11\n\t"
			"vpslld\t$1,\t%%zmm2,\t%%zmm2\n\t"
			"vpord\t%%zmm1,\t%%zmm10,\t%%zmm10%{%%k1%}\n\t"
			"vpord\t%%zmm1,\t%%zmm11,\t%%zmm11%{%%k2%}\n\t"
			// x times y, y straight from the aligned copy; each group of 32 summed into one register.
			"vpmulld\t(%%r11)%{sint8%},\t%%zmm8,\t%%zmm8\n\t"
			"vpmadd231d\t16(%%r11)%{sint8%},\t%%zmm9,\t%%zmm8\n\t"
			"vpmulld\t32(%%r11)%{sint8%},\t%%zmm10,\t%%zmm10\n\t"
			"vpmadd231d\t48(%%r11)%{sint8%},\t%%zmm11,\t%%zmm10\n\t"
			"vpbroadcastd\t(%%r9)%{uint8%},\t%%zmm5\n\t"        // The scale of values 0-31.
			"vpbroadcastd\t1(%%r9)%{uint8%},\t%%zmm6\n\t"       // The scale of values 32-63.
			"add\t$2,\t%%r9\n\t"
			"add\t$32,\t%%r8\n\t"
			"add\t$64,\t%%r11\n\t"
			"cmp\t$4,\t%%ecx\n\t"
			"vpmadd231d\t%%zmm8,\t%%zmm5,\t%%zmm7\n\t"          // Scale once per group, and add.
			"vpmadd231d\t%%zmm10,\t%%zmm6,\t%%zmm7\n\t"
			"jl\t1b\n\t"

			"vbroadcastss\t(%[Y]),\t%%zmm3\n\t"                 // y->d
			"vbroadcastss\t(%[X])%{float16%},\t%%zmm4\n\t"      // x->d
			"vmulps\t%%zmm3,\t%%zmm4,\t%%zmm5\n\t"
			"vmovaps\t\t(%[RES]),\t%%zmm6\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm7,\t%%zmm9\n\t"
			"vfmadd231ps\t%%zmm5,\t%%zmm9,\t%%zmm6\n\t"
			// The min part, spread over the lanes: lane 2k gets (bsums[2k] + bsums[2k+1]) * mins[k].
			"vbroadcastss\t2(%[X])%{float16%},\t%%zmm4\n\t"     // x->dmin
			"vmulps\t%%zmm3,\t%%zmm4,\t%%zmm5\n\t"
			"vloadunpackld\t260(%[Y])%{sint16%},\t%%zmm10\n\t"  // y->bsums, 16 x int16 as int32.
			"vloadunpackhd\t324(%[Y])%{sint16%},\t%%zmm10\n\t"
			"vpaddd\t%%zmm10%{cdab%},\t%%zmm10,\t%%zmm10\n\t"
			"mov\t$0x5555,\t%%r8d\n\t"
			"kmov\t%%r8d,\t%%k1\n\t"
			"vpxord\t%%zmm11,\t%%zmm11,\t%%zmm11\n\t"
			"vloadunpackld\t8(%[SCALE])%{uint8%},\t%%zmm11%{%%k1%}\n\t"
			"vloadunpackhd\t72(%[SCALE])%{uint8%},\t%%zmm11%{%%k1%}\n\t"
			"vpmulld\t%%zmm11,\t%%zmm10,\t%%zmm12\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm12,\t%%zmm12\n\t"
			"vfnmadd231ps\t%%zmm5,\t%%zmm12,\t%%zmm6\n\t"
			"vmovaps\t\t%%zmm6,\t(%[RES])\n\t"
			:
			: [X]      "r" (x),
			  [Y]      "r" (y),
			  [YQ]     "r" (yq),
			  [SCALE]  "r" (scale),
			  [RES]    "r" (res),
			  [MASK]   "m" (lowmask),
			  [BIT5]   "m" (bit5),
			  [M]      "m" (m)
			: "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12",
			  "cc", "ecx", "k1", "k2", "r8", "r9", "r11", "memory");
}

// Prefetch for the pack functions below: y was just written by the threads that converted it to Q8_K, so
// it is in other cores' caches, and an in-order core waits ~250 cycles on every line it fetches from there.
// S points at the qs of the current block: the next block into L1, the block 4 ahead into L2.
#define GGML_KNC_PACK_PF \
  "vprefetch0\t292(%[S])\n\t"  "vprefetch0\t356(%[S])\n\t"  "vprefetch0\t420(%[S])\n\t" \
  "vprefetch0\t484(%[S])\n\t"  "vprefetch0\t548(%[S])\n\t" \
  "vprefetch1\t1168(%[S])\n\t" "vprefetch1\t1232(%[S])\n\t" "vprefetch1\t1296(%[S])\n\t" \
  "vprefetch1\t1360(%[S])\n\t" "vprefetch1\t1424(%[S])\n\t"

// Copy the 8 bit values (qs) of one Q8_K column into yq, 64 byte aligned: block b at yq + b*256.
void ggml_knc_pack_q8_K_qs_1(const void * vy, int nb, void * yq);
void ggml_knc_pack_q8_K_qs_1(const void * vy, int nb, void * yq)
{
  const uint8_t * src = (const uint8_t *) vy + offsetof(block_q8_K, qs);
  uint8_t *       dst = (uint8_t *) yq;
  for (int b = 0; b < nb; ++b, src += sizeof(block_q8_K), dst += 256) {
    __asm__ __volatile__ (
			  GGML_KNC_PACK_PF
			  "vloadunpackld\t(%[S]),\t%%zmm0\n\t"
			  "vloadunpackhd\t64(%[S]),\t%%zmm0\n\t"
			  "vloadunpackld\t64(%[S]),\t%%zmm1\n\t"
			  "vloadunpackhd\t128(%[S]),\t%%zmm1\n\t"
			  "vloadunpackld\t128(%[S]),\t%%zmm2\n\t"
			  "vloadunpackhd\t192(%[S]),\t%%zmm2\n\t"
			  "vloadunpackld\t192(%[S]),\t%%zmm3\n\t"
			  "vloadunpackhd\t256(%[S]),\t%%zmm3\n\t"
			  "vmovdqa32\t%%zmm0,\t(%[D])\n\t"
			  "vmovdqa32\t%%zmm1,\t64(%[D])\n\t"
			  "vmovdqa32\t%%zmm2,\t128(%[D])\n\t"
			  "vmovdqa32\t%%zmm3,\t192(%[D])\n\t"
			  :
			  : [S] "r" (src),
			    [D] "r" (dst)
			  : "zmm0", "zmm1", "zmm2", "zmm3", "memory");
  }
}

// One row of Q5_K times one column of Q8_K, with the column's 8 bit values taken from yq
// (packed by ggml_knc_pack_q8_K_qs_1). Bit-identical to ggml_vec_dot_q5_K_q8_K with nrc == 1.
void ggml_vec_dot_q5_K_q8_K_1a(int n, float * restrict s, const void * restrict vx, const void * restrict vy, const void * restrict yq);
void ggml_vec_dot_q5_K_q8_K_1a(int n, float * restrict s, const void * restrict vx, const void * restrict vy, const void * restrict yq)
{
  const block_q5_K * restrict x = vx;
  const block_q8_K * restrict y = vy;

  const int nb = n / QK_K;

  uint32_t utmp[4];
  float32x16_t sums;
  GGML_F32x16_VEC_ZERO(&sums);

  for (int i = 0; i < nb; ++i) {
    GGML_PHI_Q5K_SCALES(x[i].scales, utmp);
    GGML_Q5K_Q8K_BLOCK_FMA_1A(&x[i], &y[i], (const uint8_t *) yq + (size_t) i * 256, (const uint8_t *) utmp, &sums);
  }

  float sumf = 0;
  for (int l = 0; l < GGML_F32_EPR; ++l) sumf += ((float *) &sums)[l];
  *s = sumf;
}

// The 1b kernel: the 1a kernel for a whole row, so no C between the blocks: the scales are unpacked
// with vector instructions (as in 2x4a), and the float sum of the row stays in a register (zmm31).
// res: the row's float32x16_t sum, read and written; the 64 bytes after it are scratch.
// Same integer sums and the same float steps per block as 1a, so the results are bit-identical to it.
__attribute__((noinline))
void GGML_Q5K_Q8K_ROW_1B (const block_q5_K * x, const block_q8_K * y, const uint8_t * yq, int nb, float32x16_t * res)
{
  static const uint8_t lowmask = 0x0F;
  static const uint8_t bit5 = 0x10;
  static const uint8_t m = 1;
  static const uint8_t mask6 = 0x3F;
  static const int32_t idxA[16] __attribute__((aligned(64))) = { 0, 1, 2, 3,  8, 9, 10, 11,  4, 5, 6, 7,  8, 9, 10, 11 };
  static const int32_t idxB[16] __attribute__((aligned(64))) = { 0, 0, 0, 0,  0, 1, 2, 3,    0, 0, 0, 0,  4, 5, 6, 7 };

  if (nb <= 0) return;
  __asm__ __volatile__ (
			"vmovaps\t(%[RES]),\t%%zmm31\n\t"                                       // the running float sum of the row
			"lea\t64(%[RES]),\t%%r12\n\t"                                           // r12: scratch for the unpacked scales and mins of the current block
			"mov\t%[X],\t%%r13\n\t"                                                 // r13: x, block by block
			"mov\t%[Y],\t%%r15\n\t"                                                 // r15: y, block by block (d and bsums)
			"mov\t%[YQ],\t%%r11\n\t"                                                // r11: the aligned copy of y->qs; 64 bytes per pass, so 256 per block
			"mov\t%[NB],\t%%r14d\n\t"                                               // r14: blocks left
			"vpbroadcastd\t%[MASK]%{uint8%},\t%%zmm0\n\t"                           // the low nibble mask
			"vpbroadcastd\t%[BIT5]%{uint8%},\t%%zmm1\n\t"                           // the 5th bit
			"vmovdqa32\t%[IDXA],\t%%zmm13\n\t"                                      // scale unpack: where the low bits of each output byte come from
			"vmovdqa32\t%[IDXB],\t%%zmm14\n\t"                                      // and where its top two bits come from
			"vpbroadcastd\t%[MASK]%{uint8%},\t%%zmm15\n\t"                          // 0x0F
			"vpbroadcastd\t%[MASK6]%{uint8%},\t%%zmm16\n\t"                         // 0x3F
			"mov\t$0xF000,\t%%ecx\n\t"                                              // lanes 12-15: mins 4-7
			"kmov\t%%ecx,\t%%k3\n\t"
			"mov\t$0xF0F0,\t%%ecx\n\t"                                              // lanes 4-7 and 12-15: built from two parts
			"kmov\t%%ecx,\t%%k4\n\t"
			"mov\t$0x5555,\t%%ecx\n\t"                                              // the even lanes, for the mins
			"kmov\t%%ecx,\t%%k5\n\t"
			"2:\n\t"                                                              // one block
			"vprefetch0\t" Q5K_PF2_L1 "(%%r13)\n\t"
			"vprefetch0\t" Q5K_PF2_L1 "+64(%%r13)\n\t"
			"vprefetch0\t" Q5K_PF2_L1 "+128(%%r13)\n\t"
			"vprefetch1\t" Q5K_PF1_L2 "(%%r13)\n\t"
			"vprefetch1\t" Q5K_PF1_L2 "+64(%%r13)\n\t"
			"vprefetch1\t" Q5K_PF1_L2 "+128(%%r13)\n\t"
			"vloadunpackld\t4(%%r13)%{uint8%},\t%%zmm8\n\t"                         // x->scales, one byte per lane
			"vloadunpackhd\t68(%%r13)%{uint8%},\t%%zmm8\n\t"
			"vpermd\t%%zmm8,\t%%zmm13,\t%%zmm9\n\t"
			"vpermd\t%%zmm8,\t%%zmm14,\t%%zmm10\n\t"
			"vpsrld\t$4,\t%%zmm9,\t%%zmm9%{%%k3%}\n\t"
			"vpsrld\t$6,\t%%zmm10,\t%%zmm10\n\t"
			"vpslld\t$4,\t%%zmm10,\t%%zmm10\n\t"
			"vpandd\t%%zmm16,\t%%zmm9,\t%%zmm11\n\t"
			"vpandd\t%%zmm15,\t%%zmm9,\t%%zmm11%{%%k4%}\n\t"
			"vpord\t%%zmm10,\t%%zmm11,\t%%zmm11%{%%k4%}\n\t"
			"vmovdqa32\t%%zmm11%{uint8%},\t(%%r12)\n\t"                           // scales in bytes 0-7, mins in 8-15: as GGML_PHI_Q5K_SCALES
			"lea\t48(%%r13),\t%%r8\n\t"                                             // r8: x->qs
			"mov\t%%r12,\t%%r9\n\t"                                                 // r9: the scales
			"mov\t$0,\t%%ecx\n\t"
			"vpbroadcastd\t%[M]%{uint8%},\t%%zmm2\n\t"                              // the qh bit to test for: start with bit 1
			"vmovdqa32\t16(%%r13)%{uint8%},\t%%zmm3\n\t"                            // x->qh, bytes 0-15
			"vmovdqa32\t32(%%r13)%{uint8%},\t%%zmm4\n\t"                            // x->qh, bytes 16-31
			"vpxord\t%%zmm7,\t%%zmm7,\t%%zmm7\n\t"                                    // the integer sum of the block
			"1:\n\t"                                                              // one pass: 64 values
			"inc\t%%ecx\n\t"
			"vptestmd\t%%zmm3,\t%%zmm2,\t%%k1\n\t"
			"vptestmd\t%%zmm4,\t%%zmm2,\t%%k2\n\t"
			"vmovdqa32\t(%%r8)%{uint8%},\t%%zmm5\n\t"
			"vmovdqa32\t16(%%r8)%{uint8%},\t%%zmm6\n\t"
			"vpslld\t$1,\t%%zmm2,\t%%zmm2\n\t"
			"vpandd\t%%zmm0,\t%%zmm5,\t%%zmm8\n\t"
			"vpandd\t%%zmm0,\t%%zmm6,\t%%zmm9\n\t"
			"vpord\t%%zmm1,\t%%zmm8,\t%%zmm8%{%%k1%}\n\t"
			"vpord\t%%zmm1,\t%%zmm9,\t%%zmm9%{%%k2%}\n\t"
			"vptestmd\t%%zmm3,\t%%zmm2,\t%%k1\n\t"
			"vptestmd\t%%zmm4,\t%%zmm2,\t%%k2\n\t"
			"vpsrld\t$4,\t%%zmm5,\t%%zmm10\n\t"
			"vpsrld\t$4,\t%%zmm6,\t%%zmm11\n\t"
			"vpslld\t$1,\t%%zmm2,\t%%zmm2\n\t"
			"vpord\t%%zmm1,\t%%zmm10,\t%%zmm10%{%%k1%}\n\t"
			"vpord\t%%zmm1,\t%%zmm11,\t%%zmm11%{%%k2%}\n\t"
			"vpmulld\t(%%r11)%{sint8%},\t%%zmm8,\t%%zmm8\n\t"
			"vpmadd231d\t16(%%r11)%{sint8%},\t%%zmm9,\t%%zmm8\n\t"
			"vpmulld\t32(%%r11)%{sint8%},\t%%zmm10,\t%%zmm10\n\t"
			"vpmadd231d\t48(%%r11)%{sint8%},\t%%zmm11,\t%%zmm10\n\t"
			"vpbroadcastd\t(%%r9)%{uint8%},\t%%zmm5\n\t"
			"vpbroadcastd\t1(%%r9)%{uint8%},\t%%zmm6\n\t"
			"add\t$2,\t%%r9\n\t"
			"add\t$32,\t%%r8\n\t"
			"add\t$64,\t%%r11\n\t"
			"cmp\t$4,\t%%ecx\n\t"
			"vpmadd231d\t%%zmm8,\t%%zmm5,\t%%zmm7\n\t"
			"vpmadd231d\t%%zmm10,\t%%zmm6,\t%%zmm7\n\t"
			"jl\t1b\n\t"
			"vbroadcastss\t(%%r15),\t%%zmm3\n\t"                                    // y->d
			"vbroadcastss\t(%%r13)%{float16%},\t%%zmm4\n\t"                         // x->d
			"vmulps\t%%zmm3,\t%%zmm4,\t%%zmm5\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm7,\t%%zmm9\n\t"
			"vfmadd231ps\t%%zmm5,\t%%zmm9,\t%%zmm31\n\t"
			"vbroadcastss\t2(%%r13)%{float16%},\t%%zmm4\n\t"                        // x->dmin
			"vmulps\t%%zmm3,\t%%zmm4,\t%%zmm5\n\t"
			"vloadunpackld\t260(%%r15)%{sint16%},\t%%zmm10\n\t"                     // y->bsums, 16 x int16 as int32
			"vloadunpackhd\t324(%%r15)%{sint16%},\t%%zmm10\n\t"
			"vpaddd\t%%zmm10%{cdab%},\t%%zmm10,\t%%zmm10\n\t"
			"vpxord\t%%zmm11,\t%%zmm11,\t%%zmm11\n\t"
			"vloadunpackld\t8(%%r12)%{uint8%},\t%%zmm11%{%%k5%}\n\t"                // mins[k] in lane 2k
			"vloadunpackhd\t72(%%r12)%{uint8%},\t%%zmm11%{%%k5%}\n\t"
			"vpmulld\t%%zmm11,\t%%zmm10,\t%%zmm12\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm12,\t%%zmm12\n\t"
			"vfnmadd231ps\t%%zmm5,\t%%zmm12,\t%%zmm31\n\t"
			"add\t$176,\t%%r13\n\t"                                                 // next block
			"add\t$292,\t%%r15\n\t"
			"dec\t%%r14d\n\t"
			"jnz\t2b\n\t"
			"vmovaps\t%%zmm31,\t(%[RES])\n\t"
			:
			: [X]     "r" (x),
			  [Y]     "r" (y),
			  [YQ]    "r" (yq),
			  [NB]    "r" (nb),
			  [RES]   "r" (res),
			  [MASK]  "m" (lowmask),
			  [BIT5]  "m" (bit5),
			  [M]     "m" (m),
			  [MASK6] "m" (mask6),
			  [IDXA]  "m" (idxA),
			  [IDXB]  "m" (idxB)
			: "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12",
			  "zmm13", "zmm14", "zmm15", "zmm16", "zmm31",
			  "k1", "k2", "k3", "k4", "k5", "cc", "ecx", "r8", "r9", "r11", "r12", "r13", "r14", "r15", "memory");
}

// One row of Q5_K times one column of Q8_K, with the column's 8 bit values taken from yq
// (packed by ggml_knc_pack_q8_K_qs_1), in one call of the 1b kernel. Bit-identical to ggml_vec_dot_q5_K_q8_K_1a.
// The 1b kernel with its 4 passes per block unrolled: fixed offsets instead of the pass counter and the
// pointer steps, and the 8 qh test bits in zmm17-zmm24 instead of shifting one. The same arithmetic in the same
// order as GGML_Q5K_Q8K_ROW_1B, so bit-identical to it; 6% fewer cycles per block in qhbench3.
void GGML_Q5K_Q8K_ROW_1B_U (const block_q5_K * x, const block_q8_K * y, const uint8_t * yq, int nb, float32x16_t * res);
__attribute__((noinline))
void GGML_Q5K_Q8K_ROW_1B_U (const block_q5_K * x, const block_q8_K * y, const uint8_t * yq, int nb, float32x16_t * res)
{
  static const uint8_t lowmask = 0x0F;
  static const uint8_t bit5 = 0x10;
  static const uint8_t m = 1;
  static const uint8_t mask6 = 0x3F;
  static const uint8_t bits[8] = { 1, 2, 4, 8, 16, 32, 64, 128 };
  static const int32_t idxA[16] __attribute__((aligned(64))) = { 0, 1, 2, 3,  8, 9, 10, 11,  4, 5, 6, 7,  8, 9, 10, 11 };
  static const int32_t idxB[16] __attribute__((aligned(64))) = { 0, 0, 0, 0,  0, 1, 2, 3,    0, 0, 0, 0,  4, 5, 6, 7 };
  if (nb <= 0) return;
  __asm__ __volatile__ (
			"vmovaps\t(%[RES]),\t%%zmm31\n\t"                                       // the running float sum of the row
			"lea\t64(%[RES]),\t%%r12\n\t"                                           // r12: scratch for the unpacked scales and mins of the current block
			"mov\t%[X],\t%%r13\n\t"                                                 // r13: x, block by block
			"mov\t%[Y],\t%%r15\n\t"                                                 // r15: y, block by block (d and bsums)
			"mov\t%[YQ],\t%%r11\n\t"                                                // r11: the aligned copy of y->qs; 64 bytes per pass, so 256 per block
			"mov\t%[NB],\t%%r14d\n\t"                                               // r14: blocks left
			"vpbroadcastd\t%[MASK]%{uint8%},\t%%zmm0\n\t"                           // the low nibble mask
			"vpbroadcastd\t%[BIT5]%{uint8%},\t%%zmm1\n\t"                           // the 5th bit
			"vmovdqa32\t%[IDXA],\t%%zmm13\n\t"                                      // scale unpack: where the low bits of each output byte come from
			"vmovdqa32\t%[IDXB],\t%%zmm14\n\t"                                      // and where its top two bits come from
			"vpbroadcastd\t%[MASK]%{uint8%},\t%%zmm15\n\t"                          // 0x0F
			"vpbroadcastd\t%[MASK6]%{uint8%},\t%%zmm16\n\t"                         // 0x3F
			"mov\t$0xF000,\t%%ecx\n\t"                                              // lanes 12-15: mins 4-7
			"kmov\t%%ecx,\t%%k3\n\t"
			"mov\t$0xF0F0,\t%%ecx\n\t"                                              // lanes 4-7 and 12-15: built from two parts
			"kmov\t%%ecx,\t%%k4\n\t"
			"mov\t$0x5555,\t%%ecx\n\t"                                              // the even lanes, for the mins
			"kmov\t%%ecx,\t%%k5\n\t"
			"vpbroadcastd\t0(%[BITS])%{uint8%},\t%%zmm17\n\t"
			"vpbroadcastd\t1(%[BITS])%{uint8%},\t%%zmm18\n\t"
			"vpbroadcastd\t2(%[BITS])%{uint8%},\t%%zmm19\n\t"
			"vpbroadcastd\t3(%[BITS])%{uint8%},\t%%zmm20\n\t"
			"vpbroadcastd\t4(%[BITS])%{uint8%},\t%%zmm21\n\t"
			"vpbroadcastd\t5(%[BITS])%{uint8%},\t%%zmm22\n\t"
			"vpbroadcastd\t6(%[BITS])%{uint8%},\t%%zmm23\n\t"
			"vpbroadcastd\t7(%[BITS])%{uint8%},\t%%zmm24\n\t"
			"2:\n\t"                                                              // one block
			"vprefetch0\t" Q5K_PF2_L1 "(%%r13)\n\t"
			"vprefetch0\t" Q5K_PF2_L1 "+64(%%r13)\n\t"
			"vprefetch0\t" Q5K_PF2_L1 "+128(%%r13)\n\t"
			"vprefetch1\t" Q5K_PF1_L2 "(%%r13)\n\t"
			"vprefetch1\t" Q5K_PF1_L2 "+64(%%r13)\n\t"
			"vprefetch1\t" Q5K_PF1_L2 "+128(%%r13)\n\t"
			"vloadunpackld\t4(%%r13)%{uint8%},\t%%zmm8\n\t"                         // x->scales, one byte per lane
			"vloadunpackhd\t68(%%r13)%{uint8%},\t%%zmm8\n\t"
			"vpermd\t%%zmm8,\t%%zmm13,\t%%zmm9\n\t"
			"vpermd\t%%zmm8,\t%%zmm14,\t%%zmm10\n\t"
			"vpsrld\t$4,\t%%zmm9,\t%%zmm9%{%%k3%}\n\t"
			"vpsrld\t$6,\t%%zmm10,\t%%zmm10\n\t"
			"vpslld\t$4,\t%%zmm10,\t%%zmm10\n\t"
			"vpandd\t%%zmm16,\t%%zmm9,\t%%zmm11\n\t"
			"vpandd\t%%zmm15,\t%%zmm9,\t%%zmm11%{%%k4%}\n\t"
			"vpord\t%%zmm10,\t%%zmm11,\t%%zmm11%{%%k4%}\n\t"
			"vmovdqa32\t%%zmm11%{uint8%},\t(%%r12)\n\t"                           // scales in bytes 0-7, mins in 8-15: as GGML_PHI_Q5K_SCALES
			"lea\t48(%%r13),\t%%r8\n\t"                                             // r8: x->qs
			"mov\t%%r12,\t%%r9\n\t"                                                 // r9: the scales
			"vmovdqa32\t16(%%r13)%{uint8%},\t%%zmm3\n\t"                            // x->qh, bytes 0-15
			"vmovdqa32\t32(%%r13)%{uint8%},\t%%zmm4\n\t"                            // x->qh, bytes 16-31
			"vpxord\t%%zmm7,\t%%zmm7,\t%%zmm7\n\t"                                    // the integer sum of the block
			"vptestmd\t%%zmm3,\t%%zmm17,\t%%k1\n\t"
			"vptestmd\t%%zmm4,\t%%zmm17,\t%%k2\n\t"
			"vmovdqa32\t0(%%r8)%{uint8%},\t%%zmm5\n\t"
			"vmovdqa32\t16(%%r8)%{uint8%},\t%%zmm6\n\t"
			"vpandd\t%%zmm0,\t%%zmm5,\t%%zmm8\n\t"
			"vpandd\t%%zmm0,\t%%zmm6,\t%%zmm9\n\t"
			"vpord\t%%zmm1,\t%%zmm8,\t%%zmm8%{%%k1%}\n\t"
			"vpord\t%%zmm1,\t%%zmm9,\t%%zmm9%{%%k2%}\n\t"
			"vptestmd\t%%zmm3,\t%%zmm18,\t%%k1\n\t"
			"vptestmd\t%%zmm4,\t%%zmm18,\t%%k2\n\t"
			"vpsrld\t$4,\t%%zmm5,\t%%zmm10\n\t"
			"vpsrld\t$4,\t%%zmm6,\t%%zmm11\n\t"
			"vpord\t%%zmm1,\t%%zmm10,\t%%zmm10%{%%k1%}\n\t"
			"vpord\t%%zmm1,\t%%zmm11,\t%%zmm11%{%%k2%}\n\t"
			"vpmulld\t0(%%r11)%{sint8%},\t%%zmm8,\t%%zmm8\n\t"
			"vpmadd231d\t16(%%r11)%{sint8%},\t%%zmm9,\t%%zmm8\n\t"
			"vpmulld\t32(%%r11)%{sint8%},\t%%zmm10,\t%%zmm10\n\t"
			"vpmadd231d\t48(%%r11)%{sint8%},\t%%zmm11,\t%%zmm10\n\t"
			"vpbroadcastd\t0(%%r9)%{uint8%},\t%%zmm5\n\t"
			"vpbroadcastd\t1(%%r9)%{uint8%},\t%%zmm6\n\t"
			"vpmadd231d\t%%zmm8,\t%%zmm5,\t%%zmm7\n\t"
			"vpmadd231d\t%%zmm10,\t%%zmm6,\t%%zmm7\n\t"
			"vptestmd\t%%zmm3,\t%%zmm19,\t%%k1\n\t"
			"vptestmd\t%%zmm4,\t%%zmm19,\t%%k2\n\t"
			"vmovdqa32\t32(%%r8)%{uint8%},\t%%zmm5\n\t"
			"vmovdqa32\t48(%%r8)%{uint8%},\t%%zmm6\n\t"
			"vpandd\t%%zmm0,\t%%zmm5,\t%%zmm8\n\t"
			"vpandd\t%%zmm0,\t%%zmm6,\t%%zmm9\n\t"
			"vpord\t%%zmm1,\t%%zmm8,\t%%zmm8%{%%k1%}\n\t"
			"vpord\t%%zmm1,\t%%zmm9,\t%%zmm9%{%%k2%}\n\t"
			"vptestmd\t%%zmm3,\t%%zmm20,\t%%k1\n\t"
			"vptestmd\t%%zmm4,\t%%zmm20,\t%%k2\n\t"
			"vpsrld\t$4,\t%%zmm5,\t%%zmm10\n\t"
			"vpsrld\t$4,\t%%zmm6,\t%%zmm11\n\t"
			"vpord\t%%zmm1,\t%%zmm10,\t%%zmm10%{%%k1%}\n\t"
			"vpord\t%%zmm1,\t%%zmm11,\t%%zmm11%{%%k2%}\n\t"
			"vpmulld\t64(%%r11)%{sint8%},\t%%zmm8,\t%%zmm8\n\t"
			"vpmadd231d\t80(%%r11)%{sint8%},\t%%zmm9,\t%%zmm8\n\t"
			"vpmulld\t96(%%r11)%{sint8%},\t%%zmm10,\t%%zmm10\n\t"
			"vpmadd231d\t112(%%r11)%{sint8%},\t%%zmm11,\t%%zmm10\n\t"
			"vpbroadcastd\t2(%%r9)%{uint8%},\t%%zmm5\n\t"
			"vpbroadcastd\t3(%%r9)%{uint8%},\t%%zmm6\n\t"
			"vpmadd231d\t%%zmm8,\t%%zmm5,\t%%zmm7\n\t"
			"vpmadd231d\t%%zmm10,\t%%zmm6,\t%%zmm7\n\t"
			"vptestmd\t%%zmm3,\t%%zmm21,\t%%k1\n\t"
			"vptestmd\t%%zmm4,\t%%zmm21,\t%%k2\n\t"
			"vmovdqa32\t64(%%r8)%{uint8%},\t%%zmm5\n\t"
			"vmovdqa32\t80(%%r8)%{uint8%},\t%%zmm6\n\t"
			"vpandd\t%%zmm0,\t%%zmm5,\t%%zmm8\n\t"
			"vpandd\t%%zmm0,\t%%zmm6,\t%%zmm9\n\t"
			"vpord\t%%zmm1,\t%%zmm8,\t%%zmm8%{%%k1%}\n\t"
			"vpord\t%%zmm1,\t%%zmm9,\t%%zmm9%{%%k2%}\n\t"
			"vptestmd\t%%zmm3,\t%%zmm22,\t%%k1\n\t"
			"vptestmd\t%%zmm4,\t%%zmm22,\t%%k2\n\t"
			"vpsrld\t$4,\t%%zmm5,\t%%zmm10\n\t"
			"vpsrld\t$4,\t%%zmm6,\t%%zmm11\n\t"
			"vpord\t%%zmm1,\t%%zmm10,\t%%zmm10%{%%k1%}\n\t"
			"vpord\t%%zmm1,\t%%zmm11,\t%%zmm11%{%%k2%}\n\t"
			"vpmulld\t128(%%r11)%{sint8%},\t%%zmm8,\t%%zmm8\n\t"
			"vpmadd231d\t144(%%r11)%{sint8%},\t%%zmm9,\t%%zmm8\n\t"
			"vpmulld\t160(%%r11)%{sint8%},\t%%zmm10,\t%%zmm10\n\t"
			"vpmadd231d\t176(%%r11)%{sint8%},\t%%zmm11,\t%%zmm10\n\t"
			"vpbroadcastd\t4(%%r9)%{uint8%},\t%%zmm5\n\t"
			"vpbroadcastd\t5(%%r9)%{uint8%},\t%%zmm6\n\t"
			"vpmadd231d\t%%zmm8,\t%%zmm5,\t%%zmm7\n\t"
			"vpmadd231d\t%%zmm10,\t%%zmm6,\t%%zmm7\n\t"
			"vptestmd\t%%zmm3,\t%%zmm23,\t%%k1\n\t"
			"vptestmd\t%%zmm4,\t%%zmm23,\t%%k2\n\t"
			"vmovdqa32\t96(%%r8)%{uint8%},\t%%zmm5\n\t"
			"vmovdqa32\t112(%%r8)%{uint8%},\t%%zmm6\n\t"
			"vpandd\t%%zmm0,\t%%zmm5,\t%%zmm8\n\t"
			"vpandd\t%%zmm0,\t%%zmm6,\t%%zmm9\n\t"
			"vpord\t%%zmm1,\t%%zmm8,\t%%zmm8%{%%k1%}\n\t"
			"vpord\t%%zmm1,\t%%zmm9,\t%%zmm9%{%%k2%}\n\t"
			"vptestmd\t%%zmm3,\t%%zmm24,\t%%k1\n\t"
			"vptestmd\t%%zmm4,\t%%zmm24,\t%%k2\n\t"
			"vpsrld\t$4,\t%%zmm5,\t%%zmm10\n\t"
			"vpsrld\t$4,\t%%zmm6,\t%%zmm11\n\t"
			"vpord\t%%zmm1,\t%%zmm10,\t%%zmm10%{%%k1%}\n\t"
			"vpord\t%%zmm1,\t%%zmm11,\t%%zmm11%{%%k2%}\n\t"
			"vpmulld\t192(%%r11)%{sint8%},\t%%zmm8,\t%%zmm8\n\t"
			"vpmadd231d\t208(%%r11)%{sint8%},\t%%zmm9,\t%%zmm8\n\t"
			"vpmulld\t224(%%r11)%{sint8%},\t%%zmm10,\t%%zmm10\n\t"
			"vpmadd231d\t240(%%r11)%{sint8%},\t%%zmm11,\t%%zmm10\n\t"
			"vpbroadcastd\t6(%%r9)%{uint8%},\t%%zmm5\n\t"
			"vpbroadcastd\t7(%%r9)%{uint8%},\t%%zmm6\n\t"
			"vpmadd231d\t%%zmm8,\t%%zmm5,\t%%zmm7\n\t"
			"vpmadd231d\t%%zmm10,\t%%zmm6,\t%%zmm7\n\t"
			"vbroadcastss\t(%%r15),\t%%zmm3\n\t"                                    // y->d
			"vbroadcastss\t(%%r13)%{float16%},\t%%zmm4\n\t"                         // x->d
			"vmulps\t%%zmm3,\t%%zmm4,\t%%zmm5\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm7,\t%%zmm9\n\t"
			"vfmadd231ps\t%%zmm5,\t%%zmm9,\t%%zmm31\n\t"
			"vbroadcastss\t2(%%r13)%{float16%},\t%%zmm4\n\t"                        // x->dmin
			"vmulps\t%%zmm3,\t%%zmm4,\t%%zmm5\n\t"
			"vloadunpackld\t260(%%r15)%{sint16%},\t%%zmm10\n\t"                     // y->bsums, 16 x int16 as int32
			"vloadunpackhd\t324(%%r15)%{sint16%},\t%%zmm10\n\t"
			"vpaddd\t%%zmm10%{cdab%},\t%%zmm10,\t%%zmm10\n\t"
			"vpxord\t%%zmm11,\t%%zmm11,\t%%zmm11\n\t"
			"vloadunpackld\t8(%%r12)%{uint8%},\t%%zmm11%{%%k5%}\n\t"                // mins[k] in lane 2k
			"vloadunpackhd\t72(%%r12)%{uint8%},\t%%zmm11%{%%k5%}\n\t"
			"vpmulld\t%%zmm11,\t%%zmm10,\t%%zmm12\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm12,\t%%zmm12\n\t"
			"vfnmadd231ps\t%%zmm5,\t%%zmm12,\t%%zmm31\n\t"
			"add\t$256,\t%%r11\n\t"
			"add\t$176,\t%%r13\n\t"                                                 // next block
			"add\t$292,\t%%r15\n\t"
			"dec\t%%r14d\n\t"
			"jnz\t2b\n\t"
			"vmovaps\t%%zmm31,\t(%[RES])\n\t"
			:
			: [X]     "m" (x),
			  [Y]     "m" (y),
			  [YQ]    "m" (yq),
			  [NB]    "m" (nb),
			  [RES]   "r" (res),
			  [MASK]  "m" (lowmask),
			  [BIT5]  "m" (bit5),
			  [M]     "m" (m),
			  [MASK6] "m" (mask6),
			  [IDXA]  "m" (idxA),
			  [IDXB]  "m" (idxB),
			  [BITS]  "r" (bits)
			: "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12",
			  "zmm13", "zmm14", "zmm15", "zmm16", "zmm17", "zmm18", "zmm19", "zmm20", "zmm21", "zmm22", "zmm23", "zmm24", "zmm31",
			  "k1", "k2", "k3", "k4", "k5", "cc", "eax", "ecx", "edx", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15", "memory");
}
 
void ggml_vec_dot_q5_K_q8_K_1b(int n, float * restrict s, const void * restrict vx, const void * restrict vy, const void * restrict yq);
void ggml_vec_dot_q5_K_q8_K_1b(int n, float * restrict s, const void * restrict vx, const void * restrict vy, const void * restrict yq)
{
  struct {
    float32x16_t sum;
    uint8_t      scratch[128];
  } acc __attribute__((aligned(64)));

  GGML_F32x16_VEC_ZERO(&acc.sum);
  GGML_Q5K_Q8K_ROW_1B_U((const block_q5_K *) vx, (const block_q8_K *) vy, (const uint8_t *) yq, n / QK_K, &acc.sum);

  float sumf = 0;
  for (int l = 0; l < GGML_F32_EPR; ++l) sumf += ((float *) &acc.sum)[l];
  *s = sumf;
}

// vH: Q5_K blocks repacked in place for the KNC kernels (GGML_PHI_VH=0 turns it off), in the same 176 bytes. The header
// (d, dmin, scales: bytes 0-15) stays; qh and qs become, with group g = values 16g..16g+15 and lane l = value 16g+l:
//   bytes  16- 79: 16 x uint32, lane l: groups 0-5 (5 bits each) at bits 2,7,...,27; bits 0,1: the 5th bit of groups 12,13
//   bytes  80-143: 16 x uint32, lane l: groups 6-11 likewise;                        bits 0,1: the 5th bit of groups 14,15
//   bytes 144-175: 16 x uint16, lane l: the low 4 bits of groups 12-15 at bits 0,4,8,12
// So 12 of the 16 groups are one shift and one mask (or only one of them), without a qh test.
void ggml_knc_repack_q5_K_vh(void * vx, int64_t nb);
void ggml_knc_repack_q5_K_vh(void * vx, int64_t nb)
{
  _Static_assert(sizeof(block_q5_K) == 176, "the vH layout is for 176 byte Q5_K blocks");
  uint8_t * out = (uint8_t *) vx;
  for (int64_t b = 0; b < nb; b++, out += 176) {
    uint8_t in[176], q[256];
    memcpy(in, out, 176);
    const uint8_t * qh = in + 16, * qs = in + 48;
    for (int i = 0; i < 256; i++) {
      const int j = i / 32, w = i % 32;
      q[i] = ((qs[32*(j/2) + w] >> (4*(j%2))) & 15) | (((qh[w] >> j) & 1) << 4);
    }
    for (int l = 0; l < 16; l++) {
      uint32_t a = 0, c = 0; uint16_t d = 0;
      for (int k = 0; k < 6; k++) { a |= (uint32_t) q[16*k + l] << (2 + 5*k); c |= (uint32_t) q[16*(6+k) + l] << (2 + 5*k); }
      a |= (uint32_t) ((q[16*12 + l] >> 4) | ((q[16*13 + l] >> 4) << 1));
      c |= (uint32_t) ((q[16*14 + l] >> 4) | ((q[16*15 + l] >> 4) << 1));
      for (int k = 0; k < 4; k++) d |= (uint16_t) ((q[16*(12+k) + l] & 15) << (4*k));
      memcpy(out + 16 + 4*l, &a, 4); memcpy(out + 80 + 4*l, &c, 4); memcpy(out + 144 + 2*l, &d, 2);
    }
  }
}

// One row of vH (repacked Q5_K) times one column of Q8_K, as GGML_Q5K_Q8K_ROW_1B_U: the same arithmetic in the
// same order, so bit-identical to it on the same weights; only the unpacking of the 5 bit values differs.
// 13% fewer instructions per block, 6% fewer cycles in qhbench4 (vH).
void GGML_Q5K_Q8K_ROW_1B_VH (const block_q5_K * x, const block_q8_K * y, const uint8_t * yq, int nb, float32x16_t * res);
__attribute__((noinline))
void GGML_Q5K_Q8K_ROW_1B_VH (const block_q5_K * x, const block_q8_K * y, const uint8_t * yq, int nb, float32x16_t * res)
{
  static const uint8_t lowmask = 0x0F;
  static const uint8_t bit5 = 0x10;
  static const uint8_t m = 1;
  static const uint8_t mask6 = 0x3F;
  static const uint8_t m5 = 0x1F;
  static const uint8_t bits[8] = { 1, 2, 4, 8, 16, 32, 64, 128 };
  static const int32_t idxA[16] __attribute__((aligned(64))) = { 0, 1, 2, 3,  8, 9, 10, 11,  4, 5, 6, 7,  8, 9, 10, 11 };
  static const int32_t idxB[16] __attribute__((aligned(64))) = { 0, 0, 0, 0,  0, 1, 2, 3,    0, 0, 0, 0,  4, 5, 6, 7 };
  if (nb <= 0) return;
  __asm__ __volatile__ (
			"vmovaps\t(%[RES]),\t%%zmm31\n\t"                                       // the running float sum of the row
			"lea\t64(%[RES]),\t%%r12\n\t"                                           // r12: scratch for the unpacked scales and mins of the current block
			"mov\t%[X],\t%%r13\n\t"                                                 // r13: x, block by block
			"mov\t%[Y],\t%%r15\n\t"                                                 // r15: y, block by block (d and bsums)
			"mov\t%[YQ],\t%%r11\n\t"                                                // r11: the aligned copy of y->qs; 64 bytes per pass, so 256 per block
			"mov\t%[NB],\t%%r14d\n\t"                                               // r14: blocks left
			"vpbroadcastd\t%[M5]%{uint8%},\t%%zmm0\n\t"                             // the 5 bit mask
			"vpbroadcastd\t%[BIT5]%{uint8%},\t%%zmm1\n\t"                           // the 5th bit
			"vmovdqa32\t%[IDXA],\t%%zmm13\n\t"                                      // scale unpack: where the low bits of each output byte come from
			"vmovdqa32\t%[IDXB],\t%%zmm14\n\t"                                      // and where its top two bits come from
			"vpbroadcastd\t%[MASK]%{uint8%},\t%%zmm15\n\t"                          // 0x0F
			"vpbroadcastd\t%[MASK6]%{uint8%},\t%%zmm16\n\t"                         // 0x3F
			"mov\t$0xF000,\t%%ecx\n\t"                                              // lanes 12-15: mins 4-7
			"kmov\t%%ecx,\t%%k3\n\t"
			"mov\t$0xF0F0,\t%%ecx\n\t"                                              // lanes 4-7 and 12-15: built from two parts
			"kmov\t%%ecx,\t%%k4\n\t"
			"mov\t$0x5555,\t%%ecx\n\t"                                              // the even lanes, for the mins
			"kmov\t%%ecx,\t%%k5\n\t"
			"vpbroadcastd\t0(%[BITS])%{uint8%},\t%%zmm17\n\t"
			"vpbroadcastd\t1(%[BITS])%{uint8%},\t%%zmm18\n\t"
			"vpbroadcastd\t2(%[BITS])%{uint8%},\t%%zmm19\n\t"
			"vpbroadcastd\t3(%[BITS])%{uint8%},\t%%zmm20\n\t"
			"vpbroadcastd\t4(%[BITS])%{uint8%},\t%%zmm21\n\t"
			"vpbroadcastd\t5(%[BITS])%{uint8%},\t%%zmm22\n\t"
			"vpbroadcastd\t6(%[BITS])%{uint8%},\t%%zmm23\n\t"
			"vpbroadcastd\t7(%[BITS])%{uint8%},\t%%zmm24\n\t"
			"2:\n\t"                                                              // one block
			"vprefetch0\t" Q5K_PF2_L1 "(%%r13)\n\t"
			"vprefetch0\t" Q5K_PF2_L1 "+64(%%r13)\n\t"
			"vprefetch0\t" Q5K_PF2_L1 "+128(%%r13)\n\t"
			"vprefetch1\t" Q5K_PF1_L2 "(%%r13)\n\t"
			"vprefetch1\t" Q5K_PF1_L2 "+64(%%r13)\n\t"
			"vprefetch1\t" Q5K_PF1_L2 "+128(%%r13)\n\t"
			"vloadunpackld\t4(%%r13)%{uint8%},\t%%zmm8\n\t"                         // x->scales, one byte per lane
			"vloadunpackhd\t68(%%r13)%{uint8%},\t%%zmm8\n\t"
			"vpermd\t%%zmm8,\t%%zmm13,\t%%zmm9\n\t"
			"vpermd\t%%zmm8,\t%%zmm14,\t%%zmm10\n\t"
			"vpsrld\t$4,\t%%zmm9,\t%%zmm9%{%%k3%}\n\t"
			"vpsrld\t$6,\t%%zmm10,\t%%zmm10\n\t"
			"vpslld\t$4,\t%%zmm10,\t%%zmm10\n\t"
			"vpandd\t%%zmm16,\t%%zmm9,\t%%zmm11\n\t"
			"vpandd\t%%zmm15,\t%%zmm9,\t%%zmm11%{%%k4%}\n\t"
			"vpord\t%%zmm10,\t%%zmm11,\t%%zmm11%{%%k4%}\n\t"
			"vmovdqa32\t%%zmm11%{uint8%},\t(%%r12)\n\t"                           // scales in bytes 0-7, mins in 8-15: as GGML_PHI_Q5K_SCALES
			"mov\t%%r12,\t%%r9\n\t"                                                 // r9: the scales
			"vloadunpackld\t16(%%r13),\t%%zmm2\n\t"
			"vloadunpackhd\t80(%%r13),\t%%zmm2\n\t"
			"vloadunpackld\t80(%%r13),\t%%zmm3\n\t"
			"vloadunpackhd\t144(%%r13),\t%%zmm3\n\t"
			"vloadunpackld\t144(%%r13)%{uint16%},\t%%zmm4\n\t"
			"vloadunpackhd\t208(%%r13)%{uint16%},\t%%zmm4\n\t"
			"vpxord\t%%zmm7,\t%%zmm7,\t%%zmm7\n\t"
			"vpsrld\t$2,\t%%zmm2,\t%%zmm8\n\t"
			"vpandd\t%%zmm0,\t%%zmm8,\t%%zmm8\n\t"
			"vpsrld\t$7,\t%%zmm2,\t%%zmm9\n\t"
			"vpandd\t%%zmm0,\t%%zmm9,\t%%zmm9\n\t"
			"vpsrld\t$12,\t%%zmm2,\t%%zmm10\n\t"
			"vpandd\t%%zmm0,\t%%zmm10,\t%%zmm10\n\t"
			"vpsrld\t$17,\t%%zmm2,\t%%zmm11\n\t"
			"vpandd\t%%zmm0,\t%%zmm11,\t%%zmm11\n\t"
			"vpmulld\t0(%%r11)%{sint8%},\t%%zmm8,\t%%zmm8\n\t"
			"vpmadd231d\t16(%%r11)%{sint8%},\t%%zmm9,\t%%zmm8\n\t"
			"vpmulld\t32(%%r11)%{sint8%},\t%%zmm10,\t%%zmm10\n\t"
			"vpmadd231d\t48(%%r11)%{sint8%},\t%%zmm11,\t%%zmm10\n\t"
			"vpbroadcastd\t0(%%r9)%{uint8%},\t%%zmm5\n\t"
			"vpbroadcastd\t1(%%r9)%{uint8%},\t%%zmm6\n\t"
			"vpmadd231d\t%%zmm8,\t%%zmm5,\t%%zmm7\n\t"
			"vpmadd231d\t%%zmm10,\t%%zmm6,\t%%zmm7\n\t"
			"vpsrld\t$22,\t%%zmm2,\t%%zmm8\n\t"
			"vpandd\t%%zmm0,\t%%zmm8,\t%%zmm8\n\t"
			"vpsrld\t$27,\t%%zmm2,\t%%zmm9\n\t"
			"vpsrld\t$2,\t%%zmm3,\t%%zmm10\n\t"
			"vpandd\t%%zmm0,\t%%zmm10,\t%%zmm10\n\t"
			"vpsrld\t$7,\t%%zmm3,\t%%zmm11\n\t"
			"vpandd\t%%zmm0,\t%%zmm11,\t%%zmm11\n\t"
			"vpmulld\t64(%%r11)%{sint8%},\t%%zmm8,\t%%zmm8\n\t"
			"vpmadd231d\t80(%%r11)%{sint8%},\t%%zmm9,\t%%zmm8\n\t"
			"vpmulld\t96(%%r11)%{sint8%},\t%%zmm10,\t%%zmm10\n\t"
			"vpmadd231d\t112(%%r11)%{sint8%},\t%%zmm11,\t%%zmm10\n\t"
			"vpbroadcastd\t2(%%r9)%{uint8%},\t%%zmm5\n\t"
			"vpbroadcastd\t3(%%r9)%{uint8%},\t%%zmm6\n\t"
			"vpmadd231d\t%%zmm8,\t%%zmm5,\t%%zmm7\n\t"
			"vpmadd231d\t%%zmm10,\t%%zmm6,\t%%zmm7\n\t"
			"vpsrld\t$12,\t%%zmm3,\t%%zmm8\n\t"
			"vpandd\t%%zmm0,\t%%zmm8,\t%%zmm8\n\t"
			"vpsrld\t$17,\t%%zmm3,\t%%zmm9\n\t"
			"vpandd\t%%zmm0,\t%%zmm9,\t%%zmm9\n\t"
			"vpsrld\t$22,\t%%zmm3,\t%%zmm10\n\t"
			"vpandd\t%%zmm0,\t%%zmm10,\t%%zmm10\n\t"
			"vpsrld\t$27,\t%%zmm3,\t%%zmm11\n\t"
			"vpmulld\t128(%%r11)%{sint8%},\t%%zmm8,\t%%zmm8\n\t"
			"vpmadd231d\t144(%%r11)%{sint8%},\t%%zmm9,\t%%zmm8\n\t"
			"vpmulld\t160(%%r11)%{sint8%},\t%%zmm10,\t%%zmm10\n\t"
			"vpmadd231d\t176(%%r11)%{sint8%},\t%%zmm11,\t%%zmm10\n\t"
			"vpbroadcastd\t4(%%r9)%{uint8%},\t%%zmm5\n\t"
			"vpbroadcastd\t5(%%r9)%{uint8%},\t%%zmm6\n\t"
			"vpmadd231d\t%%zmm8,\t%%zmm5,\t%%zmm7\n\t"
			"vpmadd231d\t%%zmm10,\t%%zmm6,\t%%zmm7\n\t"
			"vptestmd\t%%zmm2,\t%%zmm17,\t%%k1\n\t"
			"vptestmd\t%%zmm2,\t%%zmm18,\t%%k2\n\t"
			"vpandd\t%%zmm15,\t%%zmm4,\t%%zmm8\n\t"
			"vpsrld\t$4,\t%%zmm4,\t%%zmm9\n\t"
			"vpandd\t%%zmm15,\t%%zmm9,\t%%zmm9\n\t"
			"vpord\t%%zmm1,\t%%zmm8,\t%%zmm8%{%%k1%}\n\t"
			"vpord\t%%zmm1,\t%%zmm9,\t%%zmm9%{%%k2%}\n\t"
			"vptestmd\t%%zmm3,\t%%zmm17,\t%%k1\n\t"
			"vptestmd\t%%zmm3,\t%%zmm18,\t%%k2\n\t"
			"vpsrld\t$8,\t%%zmm4,\t%%zmm10\n\t"
			"vpandd\t%%zmm15,\t%%zmm10,\t%%zmm10\n\t"
			"vpsrld\t$12,\t%%zmm4,\t%%zmm11\n\t"
			"vpord\t%%zmm1,\t%%zmm10,\t%%zmm10%{%%k1%}\n\t"
			"vpord\t%%zmm1,\t%%zmm11,\t%%zmm11%{%%k2%}\n\t"
			"vpmulld\t192(%%r11)%{sint8%},\t%%zmm8,\t%%zmm8\n\t"
			"vpmadd231d\t208(%%r11)%{sint8%},\t%%zmm9,\t%%zmm8\n\t"
			"vpmulld\t224(%%r11)%{sint8%},\t%%zmm10,\t%%zmm10\n\t"
			"vpmadd231d\t240(%%r11)%{sint8%},\t%%zmm11,\t%%zmm10\n\t"
			"vpbroadcastd\t6(%%r9)%{uint8%},\t%%zmm5\n\t"
			"vpbroadcastd\t7(%%r9)%{uint8%},\t%%zmm6\n\t"
			"vpmadd231d\t%%zmm8,\t%%zmm5,\t%%zmm7\n\t"
			"vpmadd231d\t%%zmm10,\t%%zmm6,\t%%zmm7\n\t"
			"vbroadcastss\t(%%r15),\t%%zmm3\n\t"                                    // y->d
			"vbroadcastss\t(%%r13)%{float16%},\t%%zmm4\n\t"                         // x->d
			"vmulps\t%%zmm3,\t%%zmm4,\t%%zmm5\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm7,\t%%zmm9\n\t"
			"vfmadd231ps\t%%zmm5,\t%%zmm9,\t%%zmm31\n\t"
			"vbroadcastss\t2(%%r13)%{float16%},\t%%zmm4\n\t"                        // x->dmin
			"vmulps\t%%zmm3,\t%%zmm4,\t%%zmm5\n\t"
			"vloadunpackld\t260(%%r15)%{sint16%},\t%%zmm10\n\t"                     // y->bsums, 16 x int16 as int32
			"vloadunpackhd\t324(%%r15)%{sint16%},\t%%zmm10\n\t"
			"vpaddd\t%%zmm10%{cdab%},\t%%zmm10,\t%%zmm10\n\t"
			"vpxord\t%%zmm11,\t%%zmm11,\t%%zmm11\n\t"
			"vloadunpackld\t8(%%r12)%{uint8%},\t%%zmm11%{%%k5%}\n\t"                // mins[k] in lane 2k
			"vloadunpackhd\t72(%%r12)%{uint8%},\t%%zmm11%{%%k5%}\n\t"
			"vpmulld\t%%zmm11,\t%%zmm10,\t%%zmm12\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm12,\t%%zmm12\n\t"
			"vfnmadd231ps\t%%zmm5,\t%%zmm12,\t%%zmm31\n\t"
			"add\t$256,\t%%r11\n\t"
			"add\t$176,\t%%r13\n\t"                                                 // next block
			"add\t$292,\t%%r15\n\t"
			"dec\t%%r14d\n\t"
			"jnz\t2b\n\t"
			"vmovaps\t%%zmm31,\t(%[RES])\n\t"
			:
			: [X]     "m" (x),
			  [Y]     "m" (y),
			  [YQ]    "m" (yq),
			  [NB]    "m" (nb),
			  [RES]   "r" (res),
			  [MASK]  "m" (lowmask),
			  [BIT5]  "m" (bit5),
			  [M]     "m" (m),
			  [MASK6] "m" (mask6),
			  [IDXA]  "m" (idxA),
			  [IDXB]  "m" (idxB),
			  [BITS]  "r" (bits),
			  [M5]    "m" (m5)
			: "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12",
			  "zmm13", "zmm14", "zmm15", "zmm16", "zmm17", "zmm18", "zmm19", "zmm20", "zmm21", "zmm22", "zmm23", "zmm24", "zmm31",
			  "k1", "k2", "k3", "k4", "k5", "cc", "eax", "ecx", "edx", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15", "memory");
}

void ggml_vec_dot_q5_K_q8_K_1b_vh(int n, float * restrict s, const void * restrict vx, const void * restrict vy, const void * restrict yq);
void ggml_vec_dot_q5_K_q8_K_1b_vh(int n, float * restrict s, const void * restrict vx, const void * restrict vy, const void * restrict yq)
{
  struct {
    float32x16_t sum;
    uint8_t      scratch[128];
  } acc __attribute__((aligned(64)));

  GGML_F32x16_VEC_ZERO(&acc.sum);
  GGML_Q5K_Q8K_ROW_1B_VH((const block_q5_K *) vx, (const block_q8_K *) vy, (const uint8_t *) yq, n / QK_K, &acc.sum);

  float sumf = 0;
  for (int l = 0; l < GGML_F32_EPR; ++l) sumf += ((float *) &acc.sum)[l];
  *s = sumf;
}

// F16 times F32 for the attention (K times q, V times the softmax rows): 8 rows of x (bx bytes apart,
// 32 byte aligned, n a multiple of 32) times 2 columns of y (or 1, for generation): s_c[r] = x_r . y_c.
// Each 16 values of a column are loaded once for all 8 rows, and the multiply-adds read the rows straight
// from memory, converting f16 to f32 on the way ({float16}): 16 multiply-adds per 4 loads, where
// ggml_vec_dot_f16_f32 needs 4 loads per multiply-add. The 16 lanes are added in the register at the end.
void ggml_knc_f16_f32_8x2(int n, const void * x, size_t bx, const float * y0, const float * y1, float * s0, float * s1);
void ggml_knc_f16_f32_8x2(int n, const void * x, size_t bx, const float * y0, const float * y1, float * s0, float * s1)
{
  const char * xp = (const char *) x;
  const float * a0 = y0;
  const float * a1 = y1;
  int np = n;
  __asm__ __volatile__ (
			"lea\t(%[X],%[BX],2),\t%%r10\n\t"
			"add\t%[BX],\t%%r10\n\t"                                                  // r10: row 3 (rows 0-2 from X, 6-7 from r12)
			"lea\t(%%r10,%[BX],2),\t%%r12\n\t"
			"add\t%[BX],\t%%r12\n\t"                                                  // r12: row 6
			"shr\t$5,\t%[N]\n\t"                                                      // 32 values per pass
			"vpxord\t%%zmm16,\t%%zmm16,\t%%zmm16\n\t"                                 // the sums: row r, column c in zmm16 + 8c + r
			"vpxord\t%%zmm17,\t%%zmm17,\t%%zmm17\n\t"
			"vpxord\t%%zmm18,\t%%zmm18,\t%%zmm18\n\t"
			"vpxord\t%%zmm19,\t%%zmm19,\t%%zmm19\n\t"
			"vpxord\t%%zmm20,\t%%zmm20,\t%%zmm20\n\t"
			"vpxord\t%%zmm21,\t%%zmm21,\t%%zmm21\n\t"
			"vpxord\t%%zmm22,\t%%zmm22,\t%%zmm22\n\t"
			"vpxord\t%%zmm23,\t%%zmm23,\t%%zmm23\n\t"
			"vpxord\t%%zmm24,\t%%zmm24,\t%%zmm24\n\t"
			"vpxord\t%%zmm25,\t%%zmm25,\t%%zmm25\n\t"
			"vpxord\t%%zmm26,\t%%zmm26,\t%%zmm26\n\t"
			"vpxord\t%%zmm27,\t%%zmm27,\t%%zmm27\n\t"
			"vpxord\t%%zmm28,\t%%zmm28,\t%%zmm28\n\t"
			"vpxord\t%%zmm29,\t%%zmm29,\t%%zmm29\n\t"
			"vpxord\t%%zmm30,\t%%zmm30,\t%%zmm30\n\t"
			"vpxord\t%%zmm31,\t%%zmm31,\t%%zmm31\n\t"
			"1:\n\t"                                                                  // one pass: 32 values of each row and column
			"vprefetch0\t256(%[X])\n\t"                                               // the rows, 8 passes ahead
			"vprefetch0\t256(%[X],%[BX],1)\n\t"
			"vprefetch0\t256(%[X],%[BX],2)\n\t"
			"vprefetch0\t256(%%r10)\n\t"
			"vprefetch0\t256(%%r10,%[BX],1)\n\t"
			"vprefetch0\t256(%%r10,%[BX],2)\n\t"
			"vprefetch0\t256(%%r12)\n\t"
			"vprefetch0\t256(%%r12,%[BX],1)\n\t"
			"vprefetch0\t512(%[Y0])\n\t"                                              // the columns
			"vprefetch0\t576(%[Y0])\n\t"
			"vprefetch0\t512(%[Y1])\n\t"
			"vprefetch0\t576(%[Y1])\n\t"
			"vloadunpackld\t(%[Y0]),\t%%zmm0\n\t"                                     // 16 values of column 0, at any alignment
			"vloadunpackhd\t64(%[Y0]),\t%%zmm0\n\t"
			"vloadunpackld\t64(%[Y0]),\t%%zmm1\n\t"                                   // and the next 16
			"vloadunpackhd\t128(%[Y0]),\t%%zmm1\n\t"
			"vloadunpackld\t(%[Y1]),\t%%zmm2\n\t"                                     // column 1
			"vloadunpackhd\t64(%[Y1]),\t%%zmm2\n\t"
			"vloadunpackld\t64(%[Y1]),\t%%zmm3\n\t"
			"vloadunpackhd\t128(%[Y1]),\t%%zmm3\n\t"
			"vfmadd231ps\t(%[X])%{float16%},\t%%zmm0,\t%%zmm16\n\t"                   // sum += x (f16 -> f32, straight from memory) * y
			"vfmadd231ps\t(%[X])%{float16%},\t%%zmm2,\t%%zmm24\n\t"
			"vfmadd231ps\t(%[X],%[BX],1)%{float16%},\t%%zmm0,\t%%zmm17\n\t"
			"vfmadd231ps\t(%[X],%[BX],1)%{float16%},\t%%zmm2,\t%%zmm25\n\t"
			"vfmadd231ps\t(%[X],%[BX],2)%{float16%},\t%%zmm0,\t%%zmm18\n\t"
			"vfmadd231ps\t(%[X],%[BX],2)%{float16%},\t%%zmm2,\t%%zmm26\n\t"
			"vfmadd231ps\t(%%r10)%{float16%},\t%%zmm0,\t%%zmm19\n\t"
			"vfmadd231ps\t(%%r10)%{float16%},\t%%zmm2,\t%%zmm27\n\t"
			"vfmadd231ps\t(%%r10,%[BX],1)%{float16%},\t%%zmm0,\t%%zmm20\n\t"
			"vfmadd231ps\t(%%r10,%[BX],1)%{float16%},\t%%zmm2,\t%%zmm28\n\t"
			"vfmadd231ps\t(%%r10,%[BX],2)%{float16%},\t%%zmm0,\t%%zmm21\n\t"
			"vfmadd231ps\t(%%r10,%[BX],2)%{float16%},\t%%zmm2,\t%%zmm29\n\t"
			"vfmadd231ps\t(%%r12)%{float16%},\t%%zmm0,\t%%zmm22\n\t"
			"vfmadd231ps\t(%%r12)%{float16%},\t%%zmm2,\t%%zmm30\n\t"
			"vfmadd231ps\t(%%r12,%[BX],1)%{float16%},\t%%zmm0,\t%%zmm23\n\t"
			"vfmadd231ps\t(%%r12,%[BX],1)%{float16%},\t%%zmm2,\t%%zmm31\n\t"
			"vfmadd231ps\t32(%[X])%{float16%},\t%%zmm1,\t%%zmm16\n\t"
			"vfmadd231ps\t32(%[X])%{float16%},\t%%zmm3,\t%%zmm24\n\t"
			"vfmadd231ps\t32(%[X],%[BX],1)%{float16%},\t%%zmm1,\t%%zmm17\n\t"
			"vfmadd231ps\t32(%[X],%[BX],1)%{float16%},\t%%zmm3,\t%%zmm25\n\t"
			"vfmadd231ps\t32(%[X],%[BX],2)%{float16%},\t%%zmm1,\t%%zmm18\n\t"
			"vfmadd231ps\t32(%[X],%[BX],2)%{float16%},\t%%zmm3,\t%%zmm26\n\t"
			"vfmadd231ps\t32(%%r10)%{float16%},\t%%zmm1,\t%%zmm19\n\t"
			"vfmadd231ps\t32(%%r10)%{float16%},\t%%zmm3,\t%%zmm27\n\t"
			"vfmadd231ps\t32(%%r10,%[BX],1)%{float16%},\t%%zmm1,\t%%zmm20\n\t"
			"vfmadd231ps\t32(%%r10,%[BX],1)%{float16%},\t%%zmm3,\t%%zmm28\n\t"
			"vfmadd231ps\t32(%%r10,%[BX],2)%{float16%},\t%%zmm1,\t%%zmm21\n\t"
			"vfmadd231ps\t32(%%r10,%[BX],2)%{float16%},\t%%zmm3,\t%%zmm29\n\t"
			"vfmadd231ps\t32(%%r12)%{float16%},\t%%zmm1,\t%%zmm22\n\t"
			"vfmadd231ps\t32(%%r12)%{float16%},\t%%zmm3,\t%%zmm30\n\t"
			"vfmadd231ps\t32(%%r12,%[BX],1)%{float16%},\t%%zmm1,\t%%zmm23\n\t"
			"vfmadd231ps\t32(%%r12,%[BX],1)%{float16%},\t%%zmm3,\t%%zmm31\n\t"
			"add\t$64,\t%[X]\n\t"
			"add\t$64,\t%%r10\n\t"
			"add\t$64,\t%%r12\n\t"
			"add\t$128,\t%[Y0]\n\t"
			"add\t$128,\t%[Y1]\n\t"
			"dec\t%[N]\n\t"
			"jnz\t1b\n\t"
			"mov\t$1,\t%%eax\n\t"                                                     // lane 0 only
			"kmov\t%%eax,\t%%k1\n\t"
			"vaddps\t%%zmm16%{cdab%},\t%%zmm16,\t%%zmm16\n\t"                         // add the 16 lanes: pairs, quads, then the 128 bit lanes
			"vaddps\t%%zmm16%{badc%},\t%%zmm16,\t%%zmm16\n\t"
			"vpermf32x4\t$0xb1,\t%%zmm16,\t%%zmm4\n\t"
			"vaddps\t%%zmm4,\t%%zmm16,\t%%zmm16\n\t"
			"vpermf32x4\t$0x4e,\t%%zmm16,\t%%zmm4\n\t"
			"vaddps\t%%zmm4,\t%%zmm16,\t%%zmm16\n\t"
			"vpackstorelps\t%%zmm16,\t0(%[S0])%{%%k1%}\n\t"                           // one float: s0[r]
			"vaddps\t%%zmm17%{cdab%},\t%%zmm17,\t%%zmm17\n\t"
			"vaddps\t%%zmm17%{badc%},\t%%zmm17,\t%%zmm17\n\t"
			"vpermf32x4\t$0xb1,\t%%zmm17,\t%%zmm4\n\t"
			"vaddps\t%%zmm4,\t%%zmm17,\t%%zmm17\n\t"
			"vpermf32x4\t$0x4e,\t%%zmm17,\t%%zmm4\n\t"
			"vaddps\t%%zmm4,\t%%zmm17,\t%%zmm17\n\t"
			"vpackstorelps\t%%zmm17,\t4(%[S0])%{%%k1%}\n\t"
			"vaddps\t%%zmm18%{cdab%},\t%%zmm18,\t%%zmm18\n\t"
			"vaddps\t%%zmm18%{badc%},\t%%zmm18,\t%%zmm18\n\t"
			"vpermf32x4\t$0xb1,\t%%zmm18,\t%%zmm4\n\t"
			"vaddps\t%%zmm4,\t%%zmm18,\t%%zmm18\n\t"
			"vpermf32x4\t$0x4e,\t%%zmm18,\t%%zmm4\n\t"
			"vaddps\t%%zmm4,\t%%zmm18,\t%%zmm18\n\t"
			"vpackstorelps\t%%zmm18,\t8(%[S0])%{%%k1%}\n\t"
			"vaddps\t%%zmm19%{cdab%},\t%%zmm19,\t%%zmm19\n\t"
			"vaddps\t%%zmm19%{badc%},\t%%zmm19,\t%%zmm19\n\t"
			"vpermf32x4\t$0xb1,\t%%zmm19,\t%%zmm4\n\t"
			"vaddps\t%%zmm4,\t%%zmm19,\t%%zmm19\n\t"
			"vpermf32x4\t$0x4e,\t%%zmm19,\t%%zmm4\n\t"
			"vaddps\t%%zmm4,\t%%zmm19,\t%%zmm19\n\t"
			"vpackstorelps\t%%zmm19,\t12(%[S0])%{%%k1%}\n\t"
			"vaddps\t%%zmm20%{cdab%},\t%%zmm20,\t%%zmm20\n\t"
			"vaddps\t%%zmm20%{badc%},\t%%zmm20,\t%%zmm20\n\t"
			"vpermf32x4\t$0xb1,\t%%zmm20,\t%%zmm4\n\t"
			"vaddps\t%%zmm4,\t%%zmm20,\t%%zmm20\n\t"
			"vpermf32x4\t$0x4e,\t%%zmm20,\t%%zmm4\n\t"
			"vaddps\t%%zmm4,\t%%zmm20,\t%%zmm20\n\t"
			"vpackstorelps\t%%zmm20,\t16(%[S0])%{%%k1%}\n\t"
			"vaddps\t%%zmm21%{cdab%},\t%%zmm21,\t%%zmm21\n\t"
			"vaddps\t%%zmm21%{badc%},\t%%zmm21,\t%%zmm21\n\t"
			"vpermf32x4\t$0xb1,\t%%zmm21,\t%%zmm4\n\t"
			"vaddps\t%%zmm4,\t%%zmm21,\t%%zmm21\n\t"
			"vpermf32x4\t$0x4e,\t%%zmm21,\t%%zmm4\n\t"
			"vaddps\t%%zmm4,\t%%zmm21,\t%%zmm21\n\t"
			"vpackstorelps\t%%zmm21,\t20(%[S0])%{%%k1%}\n\t"
			"vaddps\t%%zmm22%{cdab%},\t%%zmm22,\t%%zmm22\n\t"
			"vaddps\t%%zmm22%{badc%},\t%%zmm22,\t%%zmm22\n\t"
			"vpermf32x4\t$0xb1,\t%%zmm22,\t%%zmm4\n\t"
			"vaddps\t%%zmm4,\t%%zmm22,\t%%zmm22\n\t"
			"vpermf32x4\t$0x4e,\t%%zmm22,\t%%zmm4\n\t"
			"vaddps\t%%zmm4,\t%%zmm22,\t%%zmm22\n\t"
			"vpackstorelps\t%%zmm22,\t24(%[S0])%{%%k1%}\n\t"
			"vaddps\t%%zmm23%{cdab%},\t%%zmm23,\t%%zmm23\n\t"
			"vaddps\t%%zmm23%{badc%},\t%%zmm23,\t%%zmm23\n\t"
			"vpermf32x4\t$0xb1,\t%%zmm23,\t%%zmm4\n\t"
			"vaddps\t%%zmm4,\t%%zmm23,\t%%zmm23\n\t"
			"vpermf32x4\t$0x4e,\t%%zmm23,\t%%zmm4\n\t"
			"vaddps\t%%zmm4,\t%%zmm23,\t%%zmm23\n\t"
			"vpackstorelps\t%%zmm23,\t28(%[S0])%{%%k1%}\n\t"
			"vaddps\t%%zmm24%{cdab%},\t%%zmm24,\t%%zmm24\n\t"
			"vaddps\t%%zmm24%{badc%},\t%%zmm24,\t%%zmm24\n\t"
			"vpermf32x4\t$0xb1,\t%%zmm24,\t%%zmm4\n\t"
			"vaddps\t%%zmm4,\t%%zmm24,\t%%zmm24\n\t"
			"vpermf32x4\t$0x4e,\t%%zmm24,\t%%zmm4\n\t"
			"vaddps\t%%zmm4,\t%%zmm24,\t%%zmm24\n\t"
			"vpackstorelps\t%%zmm24,\t0(%[S1])%{%%k1%}\n\t"                           // one float: s1[r]
			"vaddps\t%%zmm25%{cdab%},\t%%zmm25,\t%%zmm25\n\t"
			"vaddps\t%%zmm25%{badc%},\t%%zmm25,\t%%zmm25\n\t"
			"vpermf32x4\t$0xb1,\t%%zmm25,\t%%zmm4\n\t"
			"vaddps\t%%zmm4,\t%%zmm25,\t%%zmm25\n\t"
			"vpermf32x4\t$0x4e,\t%%zmm25,\t%%zmm4\n\t"
			"vaddps\t%%zmm4,\t%%zmm25,\t%%zmm25\n\t"
			"vpackstorelps\t%%zmm25,\t4(%[S1])%{%%k1%}\n\t"
			"vaddps\t%%zmm26%{cdab%},\t%%zmm26,\t%%zmm26\n\t"
			"vaddps\t%%zmm26%{badc%},\t%%zmm26,\t%%zmm26\n\t"
			"vpermf32x4\t$0xb1,\t%%zmm26,\t%%zmm4\n\t"
			"vaddps\t%%zmm4,\t%%zmm26,\t%%zmm26\n\t"
			"vpermf32x4\t$0x4e,\t%%zmm26,\t%%zmm4\n\t"
			"vaddps\t%%zmm4,\t%%zmm26,\t%%zmm26\n\t"
			"vpackstorelps\t%%zmm26,\t8(%[S1])%{%%k1%}\n\t"
			"vaddps\t%%zmm27%{cdab%},\t%%zmm27,\t%%zmm27\n\t"
			"vaddps\t%%zmm27%{badc%},\t%%zmm27,\t%%zmm27\n\t"
			"vpermf32x4\t$0xb1,\t%%zmm27,\t%%zmm4\n\t"
			"vaddps\t%%zmm4,\t%%zmm27,\t%%zmm27\n\t"
			"vpermf32x4\t$0x4e,\t%%zmm27,\t%%zmm4\n\t"
			"vaddps\t%%zmm4,\t%%zmm27,\t%%zmm27\n\t"
			"vpackstorelps\t%%zmm27,\t12(%[S1])%{%%k1%}\n\t"
			"vaddps\t%%zmm28%{cdab%},\t%%zmm28,\t%%zmm28\n\t"
			"vaddps\t%%zmm28%{badc%},\t%%zmm28,\t%%zmm28\n\t"
			"vpermf32x4\t$0xb1,\t%%zmm28,\t%%zmm4\n\t"
			"vaddps\t%%zmm4,\t%%zmm28,\t%%zmm28\n\t"
			"vpermf32x4\t$0x4e,\t%%zmm28,\t%%zmm4\n\t"
			"vaddps\t%%zmm4,\t%%zmm28,\t%%zmm28\n\t"
			"vpackstorelps\t%%zmm28,\t16(%[S1])%{%%k1%}\n\t"
			"vaddps\t%%zmm29%{cdab%},\t%%zmm29,\t%%zmm29\n\t"
			"vaddps\t%%zmm29%{badc%},\t%%zmm29,\t%%zmm29\n\t"
			"vpermf32x4\t$0xb1,\t%%zmm29,\t%%zmm4\n\t"
			"vaddps\t%%zmm4,\t%%zmm29,\t%%zmm29\n\t"
			"vpermf32x4\t$0x4e,\t%%zmm29,\t%%zmm4\n\t"
			"vaddps\t%%zmm4,\t%%zmm29,\t%%zmm29\n\t"
			"vpackstorelps\t%%zmm29,\t20(%[S1])%{%%k1%}\n\t"
			"vaddps\t%%zmm30%{cdab%},\t%%zmm30,\t%%zmm30\n\t"
			"vaddps\t%%zmm30%{badc%},\t%%zmm30,\t%%zmm30\n\t"
			"vpermf32x4\t$0xb1,\t%%zmm30,\t%%zmm4\n\t"
			"vaddps\t%%zmm4,\t%%zmm30,\t%%zmm30\n\t"
			"vpermf32x4\t$0x4e,\t%%zmm30,\t%%zmm4\n\t"
			"vaddps\t%%zmm4,\t%%zmm30,\t%%zmm30\n\t"
			"vpackstorelps\t%%zmm30,\t24(%[S1])%{%%k1%}\n\t"
			"vaddps\t%%zmm31%{cdab%},\t%%zmm31,\t%%zmm31\n\t"
			"vaddps\t%%zmm31%{badc%},\t%%zmm31,\t%%zmm31\n\t"
			"vpermf32x4\t$0xb1,\t%%zmm31,\t%%zmm4\n\t"
			"vaddps\t%%zmm4,\t%%zmm31,\t%%zmm31\n\t"
			"vpermf32x4\t$0x4e,\t%%zmm31,\t%%zmm4\n\t"
			"vaddps\t%%zmm4,\t%%zmm31,\t%%zmm31\n\t"
			"vpackstorelps\t%%zmm31,\t28(%[S1])%{%%k1%}\n\t"
			: [X] "+r" (xp), [Y0] "+r" (a0), [Y1] "+r" (a1), [N] "+r" (np)
			: [BX] "r" (bx), [S0] "r" (s0), [S1] "r" (s1)
			: "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm16", "zmm17", "zmm18", "zmm19", "zmm20", "zmm21", "zmm22", "zmm23", "zmm24", "zmm25", "zmm26", "zmm27", "zmm28", "zmm29", "zmm30", "zmm31",
			  "k1", "cc", "eax", "r10", "r12", "memory");
}

void ggml_knc_f16_f32_8x1(int n, const void * x, size_t bx, const float * y0, float * s0);
void ggml_knc_f16_f32_8x1(int n, const void * x, size_t bx, const float * y0, float * s0)
{
  const char * xp = (const char *) x;
  const float * a0 = y0;
  int np = n;
  __asm__ __volatile__ (
			"lea\t(%[X],%[BX],2),\t%%r10\n\t"
			"add\t%[BX],\t%%r10\n\t"                                                  // r10: row 3 (rows 0-2 from X, 6-7 from r12)
			"lea\t(%%r10,%[BX],2),\t%%r12\n\t"
			"add\t%[BX],\t%%r12\n\t"                                                  // r12: row 6
			"shr\t$5,\t%[N]\n\t"                                                      // 32 values per pass
			"vpxord\t%%zmm16,\t%%zmm16,\t%%zmm16\n\t"                                 // the sums: row r, column c in zmm16 + 8c + r
			"vpxord\t%%zmm17,\t%%zmm17,\t%%zmm17\n\t"
			"vpxord\t%%zmm18,\t%%zmm18,\t%%zmm18\n\t"
			"vpxord\t%%zmm19,\t%%zmm19,\t%%zmm19\n\t"
			"vpxord\t%%zmm20,\t%%zmm20,\t%%zmm20\n\t"
			"vpxord\t%%zmm21,\t%%zmm21,\t%%zmm21\n\t"
			"vpxord\t%%zmm22,\t%%zmm22,\t%%zmm22\n\t"
			"vpxord\t%%zmm23,\t%%zmm23,\t%%zmm23\n\t"
			"1:\n\t"                                                                  // one pass: 32 values of each row and column
			"vprefetch0\t256(%[X])\n\t"                                               // the rows, 8 passes ahead
			"vprefetch0\t256(%[X],%[BX],1)\n\t"
			"vprefetch0\t256(%[X],%[BX],2)\n\t"
			"vprefetch0\t256(%%r10)\n\t"
			"vprefetch0\t256(%%r10,%[BX],1)\n\t"
			"vprefetch0\t256(%%r10,%[BX],2)\n\t"
			"vprefetch0\t256(%%r12)\n\t"
			"vprefetch0\t256(%%r12,%[BX],1)\n\t"
			"vprefetch0\t512(%[Y0])\n\t"                                              // the columns
			"vprefetch0\t576(%[Y0])\n\t"
			"vloadunpackld\t(%[Y0]),\t%%zmm0\n\t"                                     // 16 values of column 0, at any alignment
			"vloadunpackhd\t64(%[Y0]),\t%%zmm0\n\t"
			"vloadunpackld\t64(%[Y0]),\t%%zmm1\n\t"                                   // and the next 16
			"vloadunpackhd\t128(%[Y0]),\t%%zmm1\n\t"
			"vfmadd231ps\t(%[X])%{float16%},\t%%zmm0,\t%%zmm16\n\t"                   // sum += x (f16 -> f32, straight from memory) * y
			"vfmadd231ps\t(%[X],%[BX],1)%{float16%},\t%%zmm0,\t%%zmm17\n\t"
			"vfmadd231ps\t(%[X],%[BX],2)%{float16%},\t%%zmm0,\t%%zmm18\n\t"
			"vfmadd231ps\t(%%r10)%{float16%},\t%%zmm0,\t%%zmm19\n\t"
			"vfmadd231ps\t(%%r10,%[BX],1)%{float16%},\t%%zmm0,\t%%zmm20\n\t"
			"vfmadd231ps\t(%%r10,%[BX],2)%{float16%},\t%%zmm0,\t%%zmm21\n\t"
			"vfmadd231ps\t(%%r12)%{float16%},\t%%zmm0,\t%%zmm22\n\t"
			"vfmadd231ps\t(%%r12,%[BX],1)%{float16%},\t%%zmm0,\t%%zmm23\n\t"
			"vfmadd231ps\t32(%[X])%{float16%},\t%%zmm1,\t%%zmm16\n\t"
			"vfmadd231ps\t32(%[X],%[BX],1)%{float16%},\t%%zmm1,\t%%zmm17\n\t"
			"vfmadd231ps\t32(%[X],%[BX],2)%{float16%},\t%%zmm1,\t%%zmm18\n\t"
			"vfmadd231ps\t32(%%r10)%{float16%},\t%%zmm1,\t%%zmm19\n\t"
			"vfmadd231ps\t32(%%r10,%[BX],1)%{float16%},\t%%zmm1,\t%%zmm20\n\t"
			"vfmadd231ps\t32(%%r10,%[BX],2)%{float16%},\t%%zmm1,\t%%zmm21\n\t"
			"vfmadd231ps\t32(%%r12)%{float16%},\t%%zmm1,\t%%zmm22\n\t"
			"vfmadd231ps\t32(%%r12,%[BX],1)%{float16%},\t%%zmm1,\t%%zmm23\n\t"
			"add\t$64,\t%[X]\n\t"
			"add\t$64,\t%%r10\n\t"
			"add\t$64,\t%%r12\n\t"
			"add\t$128,\t%[Y0]\n\t"
			"dec\t%[N]\n\t"
			"jnz\t1b\n\t"
			"mov\t$1,\t%%eax\n\t"                                                     // lane 0 only
			"kmov\t%%eax,\t%%k1\n\t"
			"vaddps\t%%zmm16%{cdab%},\t%%zmm16,\t%%zmm16\n\t"                         // add the 16 lanes: pairs, quads, then the 128 bit lanes
			"vaddps\t%%zmm16%{badc%},\t%%zmm16,\t%%zmm16\n\t"
			"vpermf32x4\t$0xb1,\t%%zmm16,\t%%zmm4\n\t"
			"vaddps\t%%zmm4,\t%%zmm16,\t%%zmm16\n\t"
			"vpermf32x4\t$0x4e,\t%%zmm16,\t%%zmm4\n\t"
			"vaddps\t%%zmm4,\t%%zmm16,\t%%zmm16\n\t"
			"vpackstorelps\t%%zmm16,\t0(%[S0])%{%%k1%}\n\t"                           // one float: s0[r]
			"vaddps\t%%zmm17%{cdab%},\t%%zmm17,\t%%zmm17\n\t"
			"vaddps\t%%zmm17%{badc%},\t%%zmm17,\t%%zmm17\n\t"
			"vpermf32x4\t$0xb1,\t%%zmm17,\t%%zmm4\n\t"
			"vaddps\t%%zmm4,\t%%zmm17,\t%%zmm17\n\t"
			"vpermf32x4\t$0x4e,\t%%zmm17,\t%%zmm4\n\t"
			"vaddps\t%%zmm4,\t%%zmm17,\t%%zmm17\n\t"
			"vpackstorelps\t%%zmm17,\t4(%[S0])%{%%k1%}\n\t"
			"vaddps\t%%zmm18%{cdab%},\t%%zmm18,\t%%zmm18\n\t"
			"vaddps\t%%zmm18%{badc%},\t%%zmm18,\t%%zmm18\n\t"
			"vpermf32x4\t$0xb1,\t%%zmm18,\t%%zmm4\n\t"
			"vaddps\t%%zmm4,\t%%zmm18,\t%%zmm18\n\t"
			"vpermf32x4\t$0x4e,\t%%zmm18,\t%%zmm4\n\t"
			"vaddps\t%%zmm4,\t%%zmm18,\t%%zmm18\n\t"
			"vpackstorelps\t%%zmm18,\t8(%[S0])%{%%k1%}\n\t"
			"vaddps\t%%zmm19%{cdab%},\t%%zmm19,\t%%zmm19\n\t"
			"vaddps\t%%zmm19%{badc%},\t%%zmm19,\t%%zmm19\n\t"
			"vpermf32x4\t$0xb1,\t%%zmm19,\t%%zmm4\n\t"
			"vaddps\t%%zmm4,\t%%zmm19,\t%%zmm19\n\t"
			"vpermf32x4\t$0x4e,\t%%zmm19,\t%%zmm4\n\t"
			"vaddps\t%%zmm4,\t%%zmm19,\t%%zmm19\n\t"
			"vpackstorelps\t%%zmm19,\t12(%[S0])%{%%k1%}\n\t"
			"vaddps\t%%zmm20%{cdab%},\t%%zmm20,\t%%zmm20\n\t"
			"vaddps\t%%zmm20%{badc%},\t%%zmm20,\t%%zmm20\n\t"
			"vpermf32x4\t$0xb1,\t%%zmm20,\t%%zmm4\n\t"
			"vaddps\t%%zmm4,\t%%zmm20,\t%%zmm20\n\t"
			"vpermf32x4\t$0x4e,\t%%zmm20,\t%%zmm4\n\t"
			"vaddps\t%%zmm4,\t%%zmm20,\t%%zmm20\n\t"
			"vpackstorelps\t%%zmm20,\t16(%[S0])%{%%k1%}\n\t"
			"vaddps\t%%zmm21%{cdab%},\t%%zmm21,\t%%zmm21\n\t"
			"vaddps\t%%zmm21%{badc%},\t%%zmm21,\t%%zmm21\n\t"
			"vpermf32x4\t$0xb1,\t%%zmm21,\t%%zmm4\n\t"
			"vaddps\t%%zmm4,\t%%zmm21,\t%%zmm21\n\t"
			"vpermf32x4\t$0x4e,\t%%zmm21,\t%%zmm4\n\t"
			"vaddps\t%%zmm4,\t%%zmm21,\t%%zmm21\n\t"
			"vpackstorelps\t%%zmm21,\t20(%[S0])%{%%k1%}\n\t"
			"vaddps\t%%zmm22%{cdab%},\t%%zmm22,\t%%zmm22\n\t"
			"vaddps\t%%zmm22%{badc%},\t%%zmm22,\t%%zmm22\n\t"
			"vpermf32x4\t$0xb1,\t%%zmm22,\t%%zmm4\n\t"
			"vaddps\t%%zmm4,\t%%zmm22,\t%%zmm22\n\t"
			"vpermf32x4\t$0x4e,\t%%zmm22,\t%%zmm4\n\t"
			"vaddps\t%%zmm4,\t%%zmm22,\t%%zmm22\n\t"
			"vpackstorelps\t%%zmm22,\t24(%[S0])%{%%k1%}\n\t"
			"vaddps\t%%zmm23%{cdab%},\t%%zmm23,\t%%zmm23\n\t"
			"vaddps\t%%zmm23%{badc%},\t%%zmm23,\t%%zmm23\n\t"
			"vpermf32x4\t$0xb1,\t%%zmm23,\t%%zmm4\n\t"
			"vaddps\t%%zmm4,\t%%zmm23,\t%%zmm23\n\t"
			"vpermf32x4\t$0x4e,\t%%zmm23,\t%%zmm4\n\t"
			"vaddps\t%%zmm4,\t%%zmm23,\t%%zmm23\n\t"
			"vpackstorelps\t%%zmm23,\t28(%[S0])%{%%k1%}\n\t"
			: [X] "+r" (xp), [Y0] "+r" (a0), [N] "+r" (np)
			: [BX] "r" (bx), [S0] "r" (s0)
			: "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm16", "zmm17", "zmm18", "zmm19", "zmm20", "zmm21", "zmm22", "zmm23",
			  "k1", "cc", "eax", "r10", "r12", "memory");
}

// Flash attention, V part, for DV = 128: a_q[:] += sum over the n positions i of p_q[i] * V_i, for two
// queries (or one): V_i is row i of V (f16, bv bytes apart, 32 byte aligned), p_q the softmax weights of
// query q. The two output rows stay in 16 registers for all n positions; the multiply-adds read V straight
// from memory, converting f16 to f32 on the way.
void ggml_knc_fa_pv_2x128(int n, const float * p0, const float * p1, const void * v, size_t bv, float * a0, float * a1);
void ggml_knc_fa_pv_2x128(int n, const float * p0, const float * p1, const void * v, size_t bv, float * a0, float * a1)
{
  const char * vp = (const char *) v;
  int np = n;
  if (np <= 0) return;
  __asm__ __volatile__ (
			"lea\t(%[V],%[BV],4),\t%%r10\n\t"                                         // r10: 4 rows of V ahead, for the prefetch
			"vloadunpackld\t0(%[A0]),\t%%zmm16\n\t"                                   // the output rows of the query (128 floats), at any alignment
			"vloadunpackhd\t64(%[A0]),\t%%zmm16\n\t"
			"vloadunpackld\t64(%[A0]),\t%%zmm17\n\t"
			"vloadunpackhd\t128(%[A0]),\t%%zmm17\n\t"
			"vloadunpackld\t128(%[A0]),\t%%zmm18\n\t"
			"vloadunpackhd\t192(%[A0]),\t%%zmm18\n\t"
			"vloadunpackld\t192(%[A0]),\t%%zmm19\n\t"
			"vloadunpackhd\t256(%[A0]),\t%%zmm19\n\t"
			"vloadunpackld\t256(%[A0]),\t%%zmm20\n\t"
			"vloadunpackhd\t320(%[A0]),\t%%zmm20\n\t"
			"vloadunpackld\t320(%[A0]),\t%%zmm21\n\t"
			"vloadunpackhd\t384(%[A0]),\t%%zmm21\n\t"
			"vloadunpackld\t384(%[A0]),\t%%zmm22\n\t"
			"vloadunpackhd\t448(%[A0]),\t%%zmm22\n\t"
			"vloadunpackld\t448(%[A0]),\t%%zmm23\n\t"
			"vloadunpackhd\t512(%[A0]),\t%%zmm23\n\t"
			"vloadunpackld\t0(%[A1]),\t%%zmm24\n\t"
			"vloadunpackhd\t64(%[A1]),\t%%zmm24\n\t"
			"vloadunpackld\t64(%[A1]),\t%%zmm25\n\t"
			"vloadunpackhd\t128(%[A1]),\t%%zmm25\n\t"
			"vloadunpackld\t128(%[A1]),\t%%zmm26\n\t"
			"vloadunpackhd\t192(%[A1]),\t%%zmm26\n\t"
			"vloadunpackld\t192(%[A1]),\t%%zmm27\n\t"
			"vloadunpackhd\t256(%[A1]),\t%%zmm27\n\t"
			"vloadunpackld\t256(%[A1]),\t%%zmm28\n\t"
			"vloadunpackhd\t320(%[A1]),\t%%zmm28\n\t"
			"vloadunpackld\t320(%[A1]),\t%%zmm29\n\t"
			"vloadunpackhd\t384(%[A1]),\t%%zmm29\n\t"
			"vloadunpackld\t384(%[A1]),\t%%zmm30\n\t"
			"vloadunpackhd\t448(%[A1]),\t%%zmm30\n\t"
			"vloadunpackld\t448(%[A1]),\t%%zmm31\n\t"
			"vloadunpackhd\t512(%[A1]),\t%%zmm31\n\t"
			"1:\n\t"                                                                  // one row of V: 128 values, times the weight of this position for each query
			"vprefetch0\t(%%r10)\n\t"
			"vprefetch0\t64(%%r10)\n\t"
			"vprefetch0\t128(%%r10)\n\t"
			"vprefetch0\t192(%%r10)\n\t"
			"vbroadcastss\t(%[P0]),\t%%zmm0\n\t"                                      // the softmax weights of this position
			"vbroadcastss\t(%[P1]),\t%%zmm1\n\t"
			"vfmadd231ps\t(%[V])%{float16%},\t%%zmm0,\t%%zmm16\n\t"                   // out += p * V (f16 -> f32, straight from memory)
			"vfmadd231ps\t(%[V])%{float16%},\t%%zmm1,\t%%zmm24\n\t"
			"vfmadd231ps\t32(%[V])%{float16%},\t%%zmm0,\t%%zmm17\n\t"
			"vfmadd231ps\t32(%[V])%{float16%},\t%%zmm1,\t%%zmm25\n\t"
			"vfmadd231ps\t64(%[V])%{float16%},\t%%zmm0,\t%%zmm18\n\t"
			"vfmadd231ps\t64(%[V])%{float16%},\t%%zmm1,\t%%zmm26\n\t"
			"vfmadd231ps\t96(%[V])%{float16%},\t%%zmm0,\t%%zmm19\n\t"
			"vfmadd231ps\t96(%[V])%{float16%},\t%%zmm1,\t%%zmm27\n\t"
			"vfmadd231ps\t128(%[V])%{float16%},\t%%zmm0,\t%%zmm20\n\t"
			"vfmadd231ps\t128(%[V])%{float16%},\t%%zmm1,\t%%zmm28\n\t"
			"vfmadd231ps\t160(%[V])%{float16%},\t%%zmm0,\t%%zmm21\n\t"
			"vfmadd231ps\t160(%[V])%{float16%},\t%%zmm1,\t%%zmm29\n\t"
			"vfmadd231ps\t192(%[V])%{float16%},\t%%zmm0,\t%%zmm22\n\t"
			"vfmadd231ps\t192(%[V])%{float16%},\t%%zmm1,\t%%zmm30\n\t"
			"vfmadd231ps\t224(%[V])%{float16%},\t%%zmm0,\t%%zmm23\n\t"
			"vfmadd231ps\t224(%[V])%{float16%},\t%%zmm1,\t%%zmm31\n\t"
			"add\t$4,\t%[P0]\n\t"
			"add\t$4,\t%[P1]\n\t"
			"add\t%[BV],\t%[V]\n\t"
			"add\t%[BV],\t%%r10\n\t"
			"dec\t%[N]\n\t"
			"jnz\t1b\n\t"
			"vpackstorelps\t%%zmm16,\t0(%[A0])\n\t"
			"vpackstorehps\t%%zmm16,\t64(%[A0])\n\t"
			"vpackstorelps\t%%zmm17,\t64(%[A0])\n\t"
			"vpackstorehps\t%%zmm17,\t128(%[A0])\n\t"
			"vpackstorelps\t%%zmm18,\t128(%[A0])\n\t"
			"vpackstorehps\t%%zmm18,\t192(%[A0])\n\t"
			"vpackstorelps\t%%zmm19,\t192(%[A0])\n\t"
			"vpackstorehps\t%%zmm19,\t256(%[A0])\n\t"
			"vpackstorelps\t%%zmm20,\t256(%[A0])\n\t"
			"vpackstorehps\t%%zmm20,\t320(%[A0])\n\t"
			"vpackstorelps\t%%zmm21,\t320(%[A0])\n\t"
			"vpackstorehps\t%%zmm21,\t384(%[A0])\n\t"
			"vpackstorelps\t%%zmm22,\t384(%[A0])\n\t"
			"vpackstorehps\t%%zmm22,\t448(%[A0])\n\t"
			"vpackstorelps\t%%zmm23,\t448(%[A0])\n\t"
			"vpackstorehps\t%%zmm23,\t512(%[A0])\n\t"
			"vpackstorelps\t%%zmm24,\t0(%[A1])\n\t"
			"vpackstorehps\t%%zmm24,\t64(%[A1])\n\t"
			"vpackstorelps\t%%zmm25,\t64(%[A1])\n\t"
			"vpackstorehps\t%%zmm25,\t128(%[A1])\n\t"
			"vpackstorelps\t%%zmm26,\t128(%[A1])\n\t"
			"vpackstorehps\t%%zmm26,\t192(%[A1])\n\t"
			"vpackstorelps\t%%zmm27,\t192(%[A1])\n\t"
			"vpackstorehps\t%%zmm27,\t256(%[A1])\n\t"
			"vpackstorelps\t%%zmm28,\t256(%[A1])\n\t"
			"vpackstorehps\t%%zmm28,\t320(%[A1])\n\t"
			"vpackstorelps\t%%zmm29,\t320(%[A1])\n\t"
			"vpackstorehps\t%%zmm29,\t384(%[A1])\n\t"
			"vpackstorelps\t%%zmm30,\t384(%[A1])\n\t"
			"vpackstorehps\t%%zmm30,\t448(%[A1])\n\t"
			"vpackstorelps\t%%zmm31,\t448(%[A1])\n\t"
			"vpackstorehps\t%%zmm31,\t512(%[A1])\n\t"
			: [N] "+r" (np), [P0] "+r" (p0), [P1] "+r" (p1), [V] "+r" (vp)
			: [BV] "r" (bv), [A0] "r" (a0), [A1] "r" (a1)
			: "zmm0", "zmm1", "zmm16", "zmm17", "zmm18", "zmm19", "zmm20", "zmm21", "zmm22", "zmm23", "zmm24", "zmm25", "zmm26", "zmm27", "zmm28", "zmm29", "zmm30", "zmm31", "cc", "r10", "memory");
}

void ggml_knc_fa_pv_1x128(int n, const float * p0, const void * v, size_t bv, float * a0);
void ggml_knc_fa_pv_1x128(int n, const float * p0, const void * v, size_t bv, float * a0)
{
  const char * vp = (const char *) v;
  int np = n;
  if (np <= 0) return;
  __asm__ __volatile__ (
			"lea\t(%[V],%[BV],4),\t%%r10\n\t"                                         // r10: 4 rows of V ahead, for the prefetch
			"vloadunpackld\t0(%[A0]),\t%%zmm16\n\t"                                   // the output rows of the query (128 floats), at any alignment
			"vloadunpackhd\t64(%[A0]),\t%%zmm16\n\t"
			"vloadunpackld\t64(%[A0]),\t%%zmm17\n\t"
			"vloadunpackhd\t128(%[A0]),\t%%zmm17\n\t"
			"vloadunpackld\t128(%[A0]),\t%%zmm18\n\t"
			"vloadunpackhd\t192(%[A0]),\t%%zmm18\n\t"
			"vloadunpackld\t192(%[A0]),\t%%zmm19\n\t"
			"vloadunpackhd\t256(%[A0]),\t%%zmm19\n\t"
			"vloadunpackld\t256(%[A0]),\t%%zmm20\n\t"
			"vloadunpackhd\t320(%[A0]),\t%%zmm20\n\t"
			"vloadunpackld\t320(%[A0]),\t%%zmm21\n\t"
			"vloadunpackhd\t384(%[A0]),\t%%zmm21\n\t"
			"vloadunpackld\t384(%[A0]),\t%%zmm22\n\t"
			"vloadunpackhd\t448(%[A0]),\t%%zmm22\n\t"
			"vloadunpackld\t448(%[A0]),\t%%zmm23\n\t"
			"vloadunpackhd\t512(%[A0]),\t%%zmm23\n\t"
			"1:\n\t"                                                                  // one row of V: 128 values, times the weight of this position for each query
			"vprefetch0\t(%%r10)\n\t"
			"vprefetch0\t64(%%r10)\n\t"
			"vprefetch0\t128(%%r10)\n\t"
			"vprefetch0\t192(%%r10)\n\t"
			"vbroadcastss\t(%[P0]),\t%%zmm0\n\t"                                      // the softmax weights of this position
			"vfmadd231ps\t(%[V])%{float16%},\t%%zmm0,\t%%zmm16\n\t"                   // out += p * V (f16 -> f32, straight from memory)
			"vfmadd231ps\t32(%[V])%{float16%},\t%%zmm0,\t%%zmm17\n\t"
			"vfmadd231ps\t64(%[V])%{float16%},\t%%zmm0,\t%%zmm18\n\t"
			"vfmadd231ps\t96(%[V])%{float16%},\t%%zmm0,\t%%zmm19\n\t"
			"vfmadd231ps\t128(%[V])%{float16%},\t%%zmm0,\t%%zmm20\n\t"
			"vfmadd231ps\t160(%[V])%{float16%},\t%%zmm0,\t%%zmm21\n\t"
			"vfmadd231ps\t192(%[V])%{float16%},\t%%zmm0,\t%%zmm22\n\t"
			"vfmadd231ps\t224(%[V])%{float16%},\t%%zmm0,\t%%zmm23\n\t"
			"add\t$4,\t%[P0]\n\t"
			"add\t%[BV],\t%[V]\n\t"
			"add\t%[BV],\t%%r10\n\t"
			"dec\t%[N]\n\t"
			"jnz\t1b\n\t"
			"vpackstorelps\t%%zmm16,\t0(%[A0])\n\t"
			"vpackstorehps\t%%zmm16,\t64(%[A0])\n\t"
			"vpackstorelps\t%%zmm17,\t64(%[A0])\n\t"
			"vpackstorehps\t%%zmm17,\t128(%[A0])\n\t"
			"vpackstorelps\t%%zmm18,\t128(%[A0])\n\t"
			"vpackstorehps\t%%zmm18,\t192(%[A0])\n\t"
			"vpackstorelps\t%%zmm19,\t192(%[A0])\n\t"
			"vpackstorehps\t%%zmm19,\t256(%[A0])\n\t"
			"vpackstorelps\t%%zmm20,\t256(%[A0])\n\t"
			"vpackstorehps\t%%zmm20,\t320(%[A0])\n\t"
			"vpackstorelps\t%%zmm21,\t320(%[A0])\n\t"
			"vpackstorehps\t%%zmm21,\t384(%[A0])\n\t"
			"vpackstorelps\t%%zmm22,\t384(%[A0])\n\t"
			"vpackstorehps\t%%zmm22,\t448(%[A0])\n\t"
			"vpackstorelps\t%%zmm23,\t448(%[A0])\n\t"
			"vpackstorehps\t%%zmm23,\t512(%[A0])\n\t"
			: [N] "+r" (np), [P0] "+r" (p0), [V] "+r" (vp)
			: [BV] "r" (bv), [A0] "r" (a0)
			: "zmm0", "zmm16", "zmm17", "zmm18", "zmm19", "zmm20", "zmm21", "zmm22", "zmm23", "cc", "r10", "memory");
}

// KNC: quantize_row_q8_K with vector instructions (the reference is x87 code, and during generation the
// matrix multiplications wait for it). Per block: the largest |x| (vgmaxps), x*iscale rounded to the nearest
// even integer (vcvtfxpntps2dq), at most 127, stored as 8 bit; the bsums from the stored values. As
// quantize_row_q8_K_ref, except that x*iscale is rounded from float, where the reference may round from x87
// extended precision: a value can differ by 1 in rare ties.
void ggml_knc_quantize_row_q8_K(const float * restrict x, void * restrict vy, int64_t k);
void ggml_knc_quantize_row_q8_K(const float * restrict x, void * restrict vy, int64_t k)
{
  static const uint32_t absmask = 0x7fffffff;
  static const int32_t  c127    = 127;
  block_q8_K * restrict y  = vy;
  const int64_t         nb = k / QK_K;
  float  amaxv[16] __attribute__((aligned(64)));
  int8_t q[QK_K]   __attribute__((aligned(64)));

  for (int64_t i = 0; i < nb; ++i, x += QK_K) {
    __asm__ __volatile__ (
			  "vpbroadcastd\t%[M],\t%%zmm0\n\t"
			  "vpxord\t%%zmm1,\t%%zmm1,\t%%zmm1\n\t"
			  "mov\t%[X],\t%%r8\n\t"
			  "mov\t$16,\t%%ecx\n\t"
			  "1:\n\t"
			  "vloadunpackld\t(%%r8),\t%%zmm2\n\t"
			  "vloadunpackhd\t64(%%r8),\t%%zmm2\n\t"
			  "vpandd\t%%zmm0,\t%%zmm2,\t%%zmm2\n\t"
			  "vgmaxps\t%%zmm2,\t%%zmm1,\t%%zmm1\n\t"
			  "add\t$64,\t%%r8\n\t"
			  "dec\t%%ecx\n\t"
			  "jnz\t1b\n\t"
			  "vgmaxps\t%%zmm1%{cdab%},\t%%zmm1,\t%%zmm1\n\t"
			  "vgmaxps\t%%zmm1%{badc%},\t%%zmm1,\t%%zmm1\n\t"
			  "vpermf32x4\t$0xb1,\t%%zmm1,\t%%zmm2\n\t"
			  "vgmaxps\t%%zmm2,\t%%zmm1,\t%%zmm1\n\t"
			  "vpermf32x4\t$0x4e,\t%%zmm1,\t%%zmm2\n\t"
			  "vgmaxps\t%%zmm2,\t%%zmm1,\t%%zmm1\n\t"
			  "vmovaps\t%%zmm1,\t(%[A])\n\t"
			  :
			  : [X] "r" (x), [A] "r" (amaxv), [M] "m" (absmask)
			  : "zmm0", "zmm1", "zmm2", "ecx", "r8", "cc", "memory");
    const float amax = amaxv[0];
    if (!amax) {
      y[i].d = 0;
      memset(y[i].qs, 0, QK_K);
      memset(y[i].bsums, 0, sizeof(y[i].bsums));
      continue;
    }
    float max = 0;
    for (int j = 0; j < QK_K; ++j) {
      if (fabsf(x[j]) == amax) { max = x[j]; break; }   // the first with the largest |x|, as in the reference
    }
    const float iscale = -127.f/max;
    __asm__ __volatile__ (
			  "vbroadcastss\t%[S],\t%%zmm0\n\t"
			  "vpbroadcastd\t%[C],\t%%zmm1\n\t"
			  "mov\t%[X],\t%%r8\n\t"
			  "mov\t%[Q],\t%%r9\n\t"
			  "mov\t$16,\t%%ecx\n\t"
			  "1:\n\t"
			  "vloadunpackld\t(%%r8),\t%%zmm2\n\t"
			  "vloadunpackhd\t64(%%r8),\t%%zmm2\n\t"
			  "vmulps\t%%zmm0,\t%%zmm2,\t%%zmm2\n\t"
			  "vcvtfxpntps2dq\t$0,\t%%zmm2,\t%%zmm3\n\t"
			  "vpminsd\t%%zmm1,\t%%zmm3,\t%%zmm3\n\t"
			  "vmovdqa32\t%%zmm3%{sint8%},\t(%%r9)\n\t"
			  "add\t$64,\t%%r8\n\t"
			  "add\t$16,\t%%r9\n\t"
			  "dec\t%%ecx\n\t"
			  "jnz\t1b\n\t"
			  :
			  : [X] "r" (x), [Q] "r" (q), [S] "m" (iscale), [C] "m" (c127)
			  : "zmm0", "zmm1", "zmm2", "zmm3", "ecx", "r8", "r9", "cc", "memory");
    memcpy(y[i].qs, q, QK_K);
    for (int j = 0; j < QK_K/16; ++j) {
      int sum = 0;
      for (int ii = 0; ii < 16; ++ii) sum += q[j*16 + ii];
      y[i].bsums[j] = sum;
    }
    y[i].d = 1/iscale;
  }
}

// The nrc == 2 path of ggml_vec_dot_q5_K_q8_K(). Called from there.
void ggml_vec_dot_q5_K_q8_K_2x2(int n, float * restrict s, size_t bs, const void * restrict vx, size_t bx, const void * restrict vy, size_t by)
{
  const block_q5_K * restrict x0 = vx;
  const block_q5_K * restrict x1 = (const block_q5_K *) ((const uint8_t *) vx + bx);
  const block_q8_K * restrict y0 = vy;
  const block_q8_K * restrict y1 = (const block_q8_K *) ((const uint8_t *) vy + by);

  const int nb = n / QK_K;

  struct {
    float32x16_t sums[4];
    int32_t      sumi[16];
  } acc __attribute__((aligned(64)));
  float sumf[4] = { 0, 0, 0, 0 };

  for (int k = 0; k < 4; ++k) GGML_F32x16_VEC_ZERO(&acc.sums[k]);

  uint8_t * scales0 = (uint8_t *) acc.sumi;
  uint8_t * scales1 = (uint8_t *) acc.sumi + 16;

  for (int i = 0; i < nb; ++i) {
    GGML_Q5K_Q8K_BLOCK_FMA_2x2(&x0[i], &x1[i], &y0[i], &y1[i], scales0, scales1, acc.sums);
  }

  for (int k = 0; k < 4; ++k) {
    for (int l = 0; l < GGML_F32_EPR; ++l) sumf[k] += ((float *) &acc.sums[k])[l];
  }

  s[0]      = sumf[0];
  s[1]      = sumf[1];
  s[bs]     = sumf[2];
  s[bs + 1] = sumf[3];
}
// Like GGML_Q5K_Q8K_BLOCK_FMA_2x4, but the 8 bit values of y0..y3 come from yq: one 64 byte aligned copy of
// this super-block, column c at c*256 (see ggml_knc_pack_q8_K_qs_4). y0 and by are still used for d and bsums.
// Eight dot products of one super-block: two rows of x (x0, x1) times four columns of y.
// res[2*c + r] += x_r . y_c, for r = 0..1 and c = 0..3. The four y blocks are by bytes apart: y_c = y0 + c*by.
// The 64 bytes after res[7] (at 512 bytes from res) are scratch: the unpacked scales and mins of x0 (512) and x1 (528).
// Each pass unpacks 64 values of x0 and x1 once, and uses them for all four columns.
__attribute__((noinline))
void GGML_Q5K_Q8K_BLOCK_FMA_2x4A (const block_q5_K * x0, const block_q5_K * x1,
					       const block_q8_K * y0, size_t by, const uint8_t * yq,
					       float32x16_t * res)
{
  static const uint8_t lowmask = 0x0F;
  static const uint8_t bit5 = 0x10;
  static const uint8_t m = 1;
  static const uint8_t mask6 = 0x3F;
  static const int32_t idxA[16] __attribute__((aligned(64))) = { 0, 1, 2, 3,  8, 9, 10, 11,  4, 5, 6, 7,  8, 9, 10, 11 };
  static const int32_t idxB[16] __attribute__((aligned(64))) = { 0, 0, 0, 0,  0, 1, 2, 3,    0, 0, 0, 0,  4, 5, 6, 7 };

  __asm__ __volatile__ (
			// Prefetch the weights only: the four y blocks are reused for every pair of rows.
			"vprefetch0\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L1) "(%[X0])\n\t"
			"vprefetch0\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L1) "+64(%[X0])\n\t"
			"vprefetch0\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L1) "+128(%[X0])\n\t"
			"vprefetch0\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L1) "(%[X1])\n\t"
			"vprefetch0\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L1) "+64(%[X1])\n\t"
			"vprefetch0\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L1) "+128(%[X1])\n\t"
			"vprefetch1\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L2) "(%[X0])\n\t"
			"vprefetch1\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L2) "+64(%[X0])\n\t"
			"vprefetch1\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L2) "+128(%[X0])\n\t"
			"vprefetch1\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L2) "(%[X1])\n\t"
			"vprefetch1\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L2) "+64(%[X1])\n\t"
			"vprefetch1\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L2) "+128(%[X1])\n\t"

			"lea\t48(%[X0]),\t%%r8\n\t"                         // r8:  x0->qs, the packed 4 bit values.
			"lea\t48(%[X1]),\t%%r9\n\t"                         // r9:  x1->qs.
			"mov\t%[YQ],\t%%r10\n\t"                           // r10: the 8 bit values of y0-y3, 64 byte aligned (packed).
			"lea\t512(%[RES]),\t%%r12\n\t"                      // r12: scales of x0 (unpacked below).

			// Unpack the 6 bit scales and mins of x0 and x1 (like GGML_PHI_Q5K_SCALES), and store them
			// as bytes at r12 (x0) and 16(r12) (x1): scales in bytes 0-7, mins in bytes 8-15.
			"vloadunpackld\t4(%[X0])%{uint8%},\t%%zmm5\n\t"     // x0->scales, one byte per lane (lanes 12-15: qh, unused).
			"vloadunpackhd\t68(%[X0])%{uint8%},\t%%zmm5\n\t"
			"vloadunpackld\t4(%[X1])%{uint8%},\t%%zmm6\n\t"     // x1->scales.
			"vloadunpackhd\t68(%[X1])%{uint8%},\t%%zmm6\n\t"
			"vmovdqa32\t%[IDXA],\t%%zmm7\n\t"                   // Where each output byte's low bits come from,
			"vmovdqa32\t%[IDXB],\t%%zmm8\n\t"                   // and where its top two bits come from.
			"vpermd\t%%zmm5,\t%%zmm7,\t%%zmm9\n\t"              // x0: low bits.
			"vpermd\t%%zmm5,\t%%zmm8,\t%%zmm10\n\t"             // x0: top bits.
			"vpermd\t%%zmm6,\t%%zmm7,\t%%zmm11\n\t"             // x1: low bits.
			"vpermd\t%%zmm6,\t%%zmm8,\t%%zmm12\n\t"             // x1: top bits.
			"mov\t$0xF000,\t%%ecx\n\t"                          // Lanes 12-15: mins 4-7.
			"kmov\t%%ecx,\t%%k3\n\t"
			"mov\t$0xF0F0,\t%%ecx\n\t"                          // Lanes 4-7 and 12-15: the values built from two parts.
			"kmov\t%%ecx,\t%%k4\n\t"
			"vpbroadcastd\t%[MASK]%{uint8%},\t%%zmm13\n\t"      // 0x0F
			"vpbroadcastd\t%[MASK6]%{uint8%},\t%%zmm14\n\t"     // 0x3F
			"vpsrld\t$4,\t%%zmm9,\t%%zmm9%{%%k3%}\n\t"          // mins 4-7 take the high nibble.
			"vpsrld\t$4,\t%%zmm11,\t%%zmm11%{%%k3%}\n\t"
			"vpsrld\t$6,\t%%zmm10,\t%%zmm10\n\t"                // The top two bits of the other byte..
			"vpsrld\t$6,\t%%zmm12,\t%%zmm12\n\t"
			"vpslld\t$4,\t%%zmm10,\t%%zmm10\n\t"                // ..become bits 4 and 5.
			"vpslld\t$4,\t%%zmm12,\t%%zmm12\n\t"
			"vpandd\t%%zmm14,\t%%zmm9,\t%%zmm15\n\t"            // All lanes: the low 6 bits (right for lanes 0-3, 8-11).
			"vpandd\t%%zmm14,\t%%zmm11,\t%%zmm16\n\t"
			"vpandd\t%%zmm13,\t%%zmm9,\t%%zmm15%{%%k4%}\n\t"    // Lanes 4-7, 12-15: the low 4 bits..
			"vpandd\t%%zmm13,\t%%zmm11,\t%%zmm16%{%%k4%}\n\t"
			"vpord\t%%zmm10,\t%%zmm15,\t%%zmm15%{%%k4%}\n\t"    // ..plus the top two.
			"vpord\t%%zmm12,\t%%zmm16,\t%%zmm16%{%%k4%}\n\t"
			"vmovdqa32\t%%zmm15%{uint8%},\t(%%r12)\n\t"         // Store as 16 bytes.
			"vmovdqa32\t%%zmm16%{uint8%},\t16(%%r12)\n\t"
			"mov\t$0,\t%%ecx\n\t"                               // Our loop counter.

			"vpbroadcastd\t%[MASK]%{uint8%},\t%%zmm0\n\t"       // Load our mask.
			"vpbroadcastd\t%[BIT5]%{uint8%},\t%%zmm1\n\t"       // Load the bit we want to add (conditionally).
			"vpbroadcastd\t%[M]%{uint8%},\t%%zmm2\n\t"          // Select which bit we want to test for. Start with bit 1.
			"vmovdqa32\t16(%[X0])%{uint8%},\t%%zmm3\n\t"        // x0->qh: 16 sets of 8 packed single bits.
			"vmovdqa32\t32(%[X0])%{uint8%},\t%%zmm4\n\t"        // x0->qh: the next 16 sets.
			"vmovdqa32\t16(%[X1])%{uint8%},\t%%zmm16\n\t"       // x1->qh.
			"vmovdqa32\t32(%[X1])%{uint8%},\t%%zmm17\n\t"
			"vpxord\t%%zmm24,\t%%zmm24,\t%%zmm24\n\t"           // Empty our eight results: x0.y0,
			"vpxord\t%%zmm25,\t%%zmm25,\t%%zmm25\n\t"           //                          x1.y0,
			"vpxord\t%%zmm26,\t%%zmm26,\t%%zmm26\n\t"           //                          x0.y1,
			"vpxord\t%%zmm27,\t%%zmm27,\t%%zmm27\n\t"           //                          x1.y1,
			"vpxord\t%%zmm28,\t%%zmm28,\t%%zmm28\n\t"           //                          x0.y2,
			"vpxord\t%%zmm29,\t%%zmm29,\t%%zmm29\n\t"           //                          x1.y2,
			"vpxord\t%%zmm30,\t%%zmm30,\t%%zmm30\n\t"           //                          x0.y3,
			"vpxord\t%%zmm7,\t%%zmm7,\t%%zmm7\n\t"           //                          x1.y3.

			"1:\n\t"                                            // One pass: 64 values of x0 and x1, times 64 values of y0-y3.
			"inc\t%%ecx\n\t"

			// Unpack x0 into zmm8-zmm11 and x1 into zmm20-zmm23. Low nibbles first (values 0-31).
			"vptestmd\t%%zmm3,\t%%zmm2,\t%%k1\n\t"              // Is our selected bit set?
			"vptestmd\t%%zmm4,\t%%zmm2,\t%%k2\n\t"
			"vptestmd\t%%zmm16,\t%%zmm2,\t%%k3\n\t"
			"vptestmd\t%%zmm17,\t%%zmm2,\t%%k4\n\t"
			"vmovdqa32\t(%%r8)%{uint8%},\t%%zmm5\n\t"           // 16 bytes of x0, each holding two 4 bit values.
			"vmovdqa32\t16(%%r8)%{uint8%},\t%%zmm6\n\t"
			"vmovdqa32\t(%%r9)%{uint8%},\t%%zmm18\n\t"          // The same for x1.
			"vmovdqa32\t16(%%r9)%{uint8%},\t%%zmm19\n\t"
			"vpslld\t$1,\t%%zmm2,\t%%zmm2\n\t"                  // Select the next bit to test for.
			"vpandd\t%%zmm0,\t%%zmm5,\t%%zmm8\n\t"              // The low four bits.
			"vpandd\t%%zmm0,\t%%zmm6,\t%%zmm9\n\t"
			"vpandd\t%%zmm0,\t%%zmm18,\t%%zmm20\n\t"
			"vpandd\t%%zmm0,\t%%zmm19,\t%%zmm21\n\t"
			"vpord\t%%zmm1,\t%%zmm8,\t%%zmm8%{%%k1%}\n\t"       // Turn on bit 5 where the test passed.
			"vpord\t%%zmm1,\t%%zmm9,\t%%zmm9%{%%k2%}\n\t"
			"vpord\t%%zmm1,\t%%zmm20,\t%%zmm20%{%%k3%}\n\t"
			"vpord\t%%zmm1,\t%%zmm21,\t%%zmm21%{%%k4%}\n\t"
			// High nibbles (values 32-63).
			"vptestmd\t%%zmm3,\t%%zmm2,\t%%k1\n\t"
			"vptestmd\t%%zmm4,\t%%zmm2,\t%%k2\n\t"
			"vptestmd\t%%zmm16,\t%%zmm2,\t%%k3\n\t"
			"vptestmd\t%%zmm17,\t%%zmm2,\t%%k4\n\t"
			"vpsrld\t$4,\t%%zmm5,\t%%zmm10\n\t"                 // The high four bits.
			"vpsrld\t$4,\t%%zmm6,\t%%zmm11\n\t"
			"vpsrld\t$4,\t%%zmm18,\t%%zmm22\n\t"
			"vpsrld\t$4,\t%%zmm19,\t%%zmm23\n\t"
			"vpslld\t$1,\t%%zmm2,\t%%zmm2\n\t"                  // Select the next bit to test for.
			"vpord\t%%zmm1,\t%%zmm10,\t%%zmm10%{%%k1%}\n\t"
			"vpord\t%%zmm1,\t%%zmm11,\t%%zmm11%{%%k2%}\n\t"
			"vpord\t%%zmm1,\t%%zmm22,\t%%zmm22%{%%k3%}\n\t"
			"vpord\t%%zmm1,\t%%zmm23,\t%%zmm23%{%%k4%}\n\t"

			// Scale the unpacked values once, so all four y vectors can use them.
			"vpbroadcastd\t(%%r12)%{uint8%},\t%%zmm5\n\t"       // x0: scale for values 0-31,
			"vpbroadcastd\t1(%%r12)%{uint8%},\t%%zmm6\n\t"      //     and for values 32-63.
			"vpbroadcastd\t16(%%r12)%{uint8%},\t%%zmm18\n\t"      // x1: the same.
			"vpbroadcastd\t17(%%r12)%{uint8%},\t%%zmm19\n\t"
			"vpmulld\t%%zmm5,\t%%zmm8,\t%%zmm8\n\t"
			"vpmulld\t%%zmm5,\t%%zmm9,\t%%zmm9\n\t"
			"vpmulld\t%%zmm6,\t%%zmm10,\t%%zmm10\n\t"
			"vpmulld\t%%zmm6,\t%%zmm11,\t%%zmm11\n\t"
			"vpmulld\t%%zmm18,\t%%zmm20,\t%%zmm20\n\t"
			"vpmulld\t%%zmm18,\t%%zmm21,\t%%zmm21\n\t"
			"vpmulld\t%%zmm19,\t%%zmm22,\t%%zmm22\n\t"
			"vpmulld\t%%zmm19,\t%%zmm23,\t%%zmm23\n\t"

			// 32 multiply-adds, y straight from the packed, aligned copy: each one up-converts
			// 16 sint8 values from memory itself, so there are no separate y loads at all.
			// Column c of this pass is at c*256 + k*16 (r10). Interleaved, so each sum waits 8 instructions.
			"vpmadd231d\t(%%r10)%{sint8%},\t%%zmm8,\t%%zmm24\n\t"
			"vpmadd231d\t(%%r10)%{sint8%},\t%%zmm20,\t%%zmm25\n\t"
			"vpmadd231d\t256(%%r10)%{sint8%},\t%%zmm8,\t%%zmm26\n\t"
			"vpmadd231d\t256(%%r10)%{sint8%},\t%%zmm20,\t%%zmm27\n\t"
			"vpmadd231d\t512(%%r10)%{sint8%},\t%%zmm8,\t%%zmm28\n\t"
			"vpmadd231d\t512(%%r10)%{sint8%},\t%%zmm20,\t%%zmm29\n\t"
			"vpmadd231d\t768(%%r10)%{sint8%},\t%%zmm8,\t%%zmm30\n\t"
			"vpmadd231d\t768(%%r10)%{sint8%},\t%%zmm20,\t%%zmm7\n\t"
			"vpmadd231d\t16(%%r10)%{sint8%},\t%%zmm9,\t%%zmm24\n\t"
			"vpmadd231d\t16(%%r10)%{sint8%},\t%%zmm21,\t%%zmm25\n\t"
			"vpmadd231d\t272(%%r10)%{sint8%},\t%%zmm9,\t%%zmm26\n\t"
			"vpmadd231d\t272(%%r10)%{sint8%},\t%%zmm21,\t%%zmm27\n\t"
			"vpmadd231d\t528(%%r10)%{sint8%},\t%%zmm9,\t%%zmm28\n\t"
			"vpmadd231d\t528(%%r10)%{sint8%},\t%%zmm21,\t%%zmm29\n\t"
			"vpmadd231d\t784(%%r10)%{sint8%},\t%%zmm9,\t%%zmm30\n\t"
			"vpmadd231d\t784(%%r10)%{sint8%},\t%%zmm21,\t%%zmm7\n\t"
			"vpmadd231d\t32(%%r10)%{sint8%},\t%%zmm10,\t%%zmm24\n\t"
			"vpmadd231d\t32(%%r10)%{sint8%},\t%%zmm22,\t%%zmm25\n\t"
			"vpmadd231d\t288(%%r10)%{sint8%},\t%%zmm10,\t%%zmm26\n\t"
			"vpmadd231d\t288(%%r10)%{sint8%},\t%%zmm22,\t%%zmm27\n\t"
			"vpmadd231d\t544(%%r10)%{sint8%},\t%%zmm10,\t%%zmm28\n\t"
			"vpmadd231d\t544(%%r10)%{sint8%},\t%%zmm22,\t%%zmm29\n\t"
			"vpmadd231d\t800(%%r10)%{sint8%},\t%%zmm10,\t%%zmm30\n\t"
			"vpmadd231d\t800(%%r10)%{sint8%},\t%%zmm22,\t%%zmm7\n\t"
			"vpmadd231d\t48(%%r10)%{sint8%},\t%%zmm11,\t%%zmm24\n\t"
			"vpmadd231d\t48(%%r10)%{sint8%},\t%%zmm23,\t%%zmm25\n\t"
			"vpmadd231d\t304(%%r10)%{sint8%},\t%%zmm11,\t%%zmm26\n\t"
			"vpmadd231d\t304(%%r10)%{sint8%},\t%%zmm23,\t%%zmm27\n\t"
			"vpmadd231d\t560(%%r10)%{sint8%},\t%%zmm11,\t%%zmm28\n\t"
			"vpmadd231d\t560(%%r10)%{sint8%},\t%%zmm23,\t%%zmm29\n\t"
			"vpmadd231d\t816(%%r10)%{sint8%},\t%%zmm11,\t%%zmm30\n\t"
			"vpmadd231d\t816(%%r10)%{sint8%},\t%%zmm23,\t%%zmm7\n\t"

			"add\t$32,\t%%r8\n\t"                               // Move on.
			"add\t$32,\t%%r9\n\t"
			"add\t$64,\t%%r10\n\t"
			"add\t$2,\t%%r12\n\t"
			"cmp\t$4,\t%%ecx\n\t"                               // See if this is our last run-through.
			"jl\t1b\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm7,\t%%zmm17\n\t"           // x1.y3 as floats now: zmm7 is reused below.
			
			// y0..y3 themselves, for their d (offset 0) and bsums (offset 260).
			"mov\t%[Y0],\t%%r10\n\t"
			"lea\t(%%r10,%[BY]),\t%%r11\n\t"
			"lea\t(%%r11,%[BY]),\t%%r14\n\t"
			"lea\t(%%r14,%[BY]),\t%%r15\n\t"
			"vbroadcastss\t(%[X0])%{float16%},\t%%zmm5\n\t"     // x0->d
			"vbroadcastss\t(%[X1])%{float16%},\t%%zmm6\n\t"     // x1->d
			"vbroadcastss\t2(%[X0])%{float16%},\t%%zmm20\n\t"   // x0->dmin
			"vbroadcastss\t2(%[X1])%{float16%},\t%%zmm21\n\t"   // x1->dmin
			"mov\t$0x5555,\t%%ecx\n\t"                          // A mask with the even lanes.
			"kmov\t%%ecx,\t%%k1\n\t"
			"vpxord\t%%zmm18,\t%%zmm18,\t%%zmm18\n\t"           // The odd lanes stay 0.
			"vpxord\t%%zmm19,\t%%zmm19,\t%%zmm19\n\t"
			"vloadunpackld\t520(%[RES])%{uint8%},\t%%zmm18%{%%k1%}\n\t"   // x0: mins[k] in lane 2k.
			"vloadunpackhd\t584(%[RES])%{uint8%},\t%%zmm18%{%%k1%}\n\t"
			"vloadunpackld\t536(%[RES])%{uint8%},\t%%zmm19%{%%k1%}\n\t"   // x1: the same.
			"vloadunpackhd\t600(%[RES])%{uint8%},\t%%zmm19%{%%k1%}\n\t"
			
			// Column 0: res[0] (x0.y0) and res[1] (x1.y0).
			"vbroadcastss\t(%%r10),\t%%zmm7\n\t"            // y0->d
			"vmulps\t%%zmm7,\t%%zmm5,\t%%zmm8\n\t"              // x0->d * y->d
			"vmulps\t%%zmm7,\t%%zmm6,\t%%zmm9\n\t"              // x1->d * y->d
			"vmulps\t%%zmm7,\t%%zmm20,\t%%zmm14\n\t"            // x0->dmin * y->d
			"vmulps\t%%zmm7,\t%%zmm21,\t%%zmm15\n\t"            // x1->dmin * y->d
			"vcvtfxpntdq2ps\t$0,%%zmm24,\t%%zmm10\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm25,\t%%zmm11\n\t"
			"vmovaps\t(%[RES]),\t%%zmm12\n\t"
			"vmovaps\t64(%[RES]),\t%%zmm13\n\t"
			"vfmadd231ps\t%%zmm8,\t%%zmm10,\t%%zmm12\n\t"
			"vfmadd231ps\t%%zmm9,\t%%zmm11,\t%%zmm13\n\t"
			"vloadunpackld\t260(%%r10)%{sint16%},\t%%zmm16\n\t"    // y0->bsums, 16 x int16 as int32.
			"vloadunpackhd\t324(%%r10)%{sint16%},\t%%zmm16\n\t"
			"vpaddd\t%%zmm16%{cdab%},\t%%zmm16,\t%%zmm16\n\t"   // lane 2k: bsums[2k] + bsums[2k+1].
			"vpmulld\t%%zmm18,\t%%zmm16,\t%%zmm10\n\t"
			"vpmulld\t%%zmm19,\t%%zmm16,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm10,\t%%zmm10\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm11,\t%%zmm11\n\t"
			"vfnmadd231ps\t%%zmm14,\t%%zmm10,\t%%zmm12\n\t"     // res -= dmin * y->d * that, in all lanes.
			"vfnmadd231ps\t%%zmm15,\t%%zmm11,\t%%zmm13\n\t"
			"vmovaps\t%%zmm12,\t(%[RES])\n\t"
			"vmovaps\t%%zmm13,\t64(%[RES])\n\t"
			
			// Column 1: res[2] and res[3].
			"vbroadcastss\t(%%r11),\t%%zmm7\n\t"
			"vmulps\t%%zmm7,\t%%zmm5,\t%%zmm8\n\t"
			"vmulps\t%%zmm7,\t%%zmm6,\t%%zmm9\n\t"
			"vmulps\t%%zmm7,\t%%zmm20,\t%%zmm14\n\t"
			"vmulps\t%%zmm7,\t%%zmm21,\t%%zmm15\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm26,\t%%zmm10\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm27,\t%%zmm11\n\t"
			"vmovaps\t128(%[RES]),\t%%zmm12\n\t"
			"vmovaps\t192(%[RES]),\t%%zmm13\n\t"
			"vfmadd231ps\t%%zmm8,\t%%zmm10,\t%%zmm12\n\t"
			"vfmadd231ps\t%%zmm9,\t%%zmm11,\t%%zmm13\n\t"
			"vloadunpackld\t260(%%r11)%{sint16%},\t%%zmm16\n\t"
			"vloadunpackhd\t324(%%r11)%{sint16%},\t%%zmm16\n\t"
			"vpaddd\t%%zmm16%{cdab%},\t%%zmm16,\t%%zmm16\n\t"
			"vpmulld\t%%zmm18,\t%%zmm16,\t%%zmm10\n\t"
			"vpmulld\t%%zmm19,\t%%zmm16,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm10,\t%%zmm10\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm11,\t%%zmm11\n\t"
			"vfnmadd231ps\t%%zmm14,\t%%zmm10,\t%%zmm12\n\t"
			"vfnmadd231ps\t%%zmm15,\t%%zmm11,\t%%zmm13\n\t"
			"vmovaps\t%%zmm12,\t128(%[RES])\n\t"
			"vmovaps\t%%zmm13,\t192(%[RES])\n\t"
			
			// Column 2: res[4] and res[5].
			"vbroadcastss\t(%%r14),\t%%zmm7\n\t"
			"vmulps\t%%zmm7,\t%%zmm5,\t%%zmm8\n\t"
			"vmulps\t%%zmm7,\t%%zmm6,\t%%zmm9\n\t"
			"vmulps\t%%zmm7,\t%%zmm20,\t%%zmm14\n\t"
			"vmulps\t%%zmm7,\t%%zmm21,\t%%zmm15\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm28,\t%%zmm10\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm29,\t%%zmm11\n\t"
			"vmovaps\t256(%[RES]),\t%%zmm12\n\t"
			"vmovaps\t320(%[RES]),\t%%zmm13\n\t"
			"vfmadd231ps\t%%zmm8,\t%%zmm10,\t%%zmm12\n\t"
			"vfmadd231ps\t%%zmm9,\t%%zmm11,\t%%zmm13\n\t"
			"vloadunpackld\t260(%%r14)%{sint16%},\t%%zmm16\n\t"
			"vloadunpackhd\t324(%%r14)%{sint16%},\t%%zmm16\n\t"
			"vpaddd\t%%zmm16%{cdab%},\t%%zmm16,\t%%zmm16\n\t"
			"vpmulld\t%%zmm18,\t%%zmm16,\t%%zmm10\n\t"
			"vpmulld\t%%zmm19,\t%%zmm16,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm10,\t%%zmm10\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm11,\t%%zmm11\n\t"
			"vfnmadd231ps\t%%zmm14,\t%%zmm10,\t%%zmm12\n\t"
			"vfnmadd231ps\t%%zmm15,\t%%zmm11,\t%%zmm13\n\t"
			"vmovaps\t%%zmm12,\t256(%[RES])\n\t"
			"vmovaps\t%%zmm13,\t320(%[RES])\n\t"
			
			// Column 3: res[6] and res[7].
			"vbroadcastss\t(%%r15),\t%%zmm7\n\t"
			"vmulps\t%%zmm7,\t%%zmm5,\t%%zmm8\n\t"
			"vmulps\t%%zmm7,\t%%zmm6,\t%%zmm9\n\t"
			"vmulps\t%%zmm7,\t%%zmm20,\t%%zmm14\n\t"
			"vmulps\t%%zmm7,\t%%zmm21,\t%%zmm15\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm30,\t%%zmm10\n\t"
			"vmovaps\t384(%[RES]),\t%%zmm12\n\t"
			"vmovaps\t448(%[RES]),\t%%zmm13\n\t"
			"vfmadd231ps\t%%zmm8,\t%%zmm10,\t%%zmm12\n\t"
			"vfmadd231ps\t%%zmm9,\t%%zmm17,\t%%zmm13\n\t"
			"vloadunpackld\t260(%%r15)%{sint16%},\t%%zmm16\n\t"
			"vloadunpackhd\t324(%%r15)%{sint16%},\t%%zmm16\n\t"
			"vpaddd\t%%zmm16%{cdab%},\t%%zmm16,\t%%zmm16\n\t"
			"vpmulld\t%%zmm18,\t%%zmm16,\t%%zmm10\n\t"
			"vpmulld\t%%zmm19,\t%%zmm16,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm10,\t%%zmm10\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm11,\t%%zmm11\n\t"
			"vfnmadd231ps\t%%zmm14,\t%%zmm10,\t%%zmm12\n\t"
			"vfnmadd231ps\t%%zmm15,\t%%zmm11,\t%%zmm13\n\t"
			"vmovaps\t%%zmm12,\t384(%[RES])\n\t"
			"vmovaps\t%%zmm13,\t448(%[RES])\n\t"
			:
			: [X0]     "r" (x0),
			  [X1]     "r" (x1),
			  [Y0]     "r" (y0),
			  [BY]     "r" (by),
			  [YQ]     "r" (yq),
			  [RES]    "r" (res),
			  [MASK]   "m" (lowmask),
			  [BIT5]   "m" (bit5),
			  [M]      "m" (m),
			  [MASK6]  "m" (mask6),
			  [IDXA]   "m" (idxA),
			  [IDXB]   "m" (idxB)
			: "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7",
			  "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15",
			  "zmm16", "zmm17", "zmm18", "zmm19", "zmm20", "zmm21", "zmm22", "zmm23",
			  "zmm24", "zmm25", "zmm26", "zmm27", "zmm28", "zmm29", "zmm30", "zmm31",
			  "k1", "k2", "k3", "k4", "cc", "ecx", "r8", "r9", "r10", "r11", "r12", "r14", "r15", "memory");
}

// Copy the 8 bit values (qs) of four Q8_K columns, by bytes apart, into yq, 64 byte aligned:
// block b, column c at yq + b*1024 + c*256. 12 vector instructions per column and block.
// Used by the 2x4 path in ggml_compute_forward_mul_mat_one_chunk(): once per 4 columns, then
// reused for every pair of weight rows of the chunk.
void ggml_knc_pack_q8_K_qs_4(const void * vy, size_t by, int nb, void * yq);
void ggml_knc_pack_q8_K_qs_4(const void * vy, size_t by, int nb, void * yq)
{
  for (int c = 0; c < 4; ++c) {
    const uint8_t * src = (const uint8_t *) vy + c * by + offsetof(block_q8_K, qs);
    uint8_t *       dst = (uint8_t *) yq + c * 256;
    for (int b = 0; b < nb; ++b, src += sizeof(block_q8_K), dst += 1024) {
      __asm__ __volatile__ (
			    GGML_KNC_PACK_PF
			    "vloadunpackld\t(%[S]),\t%%zmm0\n\t"          // 256 bytes at any 4 byte alignment,
			    "vloadunpackhd\t64(%[S]),\t%%zmm0\n\t"
			    "vloadunpackld\t64(%[S]),\t%%zmm1\n\t"
			    "vloadunpackhd\t128(%[S]),\t%%zmm1\n\t"
			    "vloadunpackld\t128(%[S]),\t%%zmm2\n\t"
			    "vloadunpackhd\t192(%[S]),\t%%zmm2\n\t"
			    "vloadunpackld\t192(%[S]),\t%%zmm3\n\t"
			    "vloadunpackhd\t256(%[S]),\t%%zmm3\n\t"
			    "vmovdqa32\t%%zmm0,\t(%[D])\n\t"              // stored 64 byte aligned.
			    "vmovdqa32\t%%zmm1,\t64(%[D])\n\t"
			    "vmovdqa32\t%%zmm2,\t128(%[D])\n\t"
			    "vmovdqa32\t%%zmm3,\t192(%[D])\n\t"
			    :
			    : [S] "r" (src),
			      [D] "r" (dst)
			    : "zmm0", "zmm1", "zmm2", "zmm3", "memory");
    }
  }
}

// The 2x8a kernel: like GGML_Q5K_Q8K_BLOCK_FMA_2x4A, for eight columns of y at once: each pass unpacks
// 64 values of x0 and x1 once and uses them for 8 columns (64 multiply-adds instead of 32). yq holds the
// 8 bit values of the eight y blocks of this super-block, 64 byte aligned: column c at c*256 (see
// ggml_knc_pack_q8_K_qs_8). y0 and by are still used for d and bsums: y_c = y0 + c*by.
// res[2*c + r] += x_r . y_c, for r = 0..1 and c = 0..7. The 128 bytes after res[15] (1024 bytes from res)
// are scratch: the unpacked scales and mins of x0 (1024) and x1 (1040).
// All 32 vector registers are in use in the loop, so the masks are memory operands ({1to16}).
// Integer sums and the same float steps per column as 2x4a, so the results are bit-identical to it.
__attribute__((noinline))
void GGML_Q5K_Q8K_BLOCK_FMA_2x8A (const block_q5_K * x0, const block_q5_K * x1,
					       const block_q8_K * y0, size_t by, const uint8_t * yq,
					       float32x16_t * res)
{
  static const uint8_t mask4 = 0x0F;
  static const uint8_t mask6 = 0x3F;
  static const int32_t low32  = 0x0F;
  static const int32_t bit532 = 0x10;
  static const int32_t bits[8] __attribute__((aligned(64))) = { 1, 2, 4, 8, 16, 32, 64, 128 };
  static const int32_t idxA[16] __attribute__((aligned(64))) = { 0, 1, 2, 3,  8, 9, 10, 11,  4, 5, 6, 7,  8, 9, 10, 11 };
  static const int32_t idxB[16] __attribute__((aligned(64))) = { 0, 0, 0, 0,  0, 1, 2, 3,    0, 0, 0, 0,  4, 5, 6, 7 };

  __asm__ __volatile__ (
			"vprefetch0\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L1) "(%[X0])\n\t"
			"vprefetch0\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L1) "+64(%[X0])\n\t"
			"vprefetch0\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L1) "+128(%[X0])\n\t"
			"vprefetch0\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L1) "(%[X1])\n\t"
			"vprefetch0\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L1) "+64(%[X1])\n\t"
			"vprefetch0\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L1) "+128(%[X1])\n\t"
			"vprefetch1\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L2) "(%[X0])\n\t"
			"vprefetch1\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L2) "+64(%[X0])\n\t"
			"vprefetch1\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L2) "+128(%[X0])\n\t"
			"vprefetch1\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L2) "(%[X1])\n\t"
			"vprefetch1\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L2) "+64(%[X1])\n\t"
			"vprefetch1\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L2) "+128(%[X1])\n\t"
			"lea\t48(%[X0]),\t%%r8\n\t"                                         // r8:  x0->qs
			"lea\t48(%[X1]),\t%%r9\n\t"                                         // r9:  x1->qs
			"mov\t%[YQ],\t%%r10\n\t"                                            // r10: the 8 bit values of y0-y7, packed and aligned
			"lea\t1024(%[RES]),\t%%r12\n\t"                                     // r12: the unpacked scales and mins (scratch after res[15])
			"lea\t%[BITS],\t%%r13\n\t"                                          // r13: the qh bit of this half pass
			"vloadunpackld\t4(%[X0])%{uint8%},\t%%zmm0\n\t"                     // x0->scales, one byte per lane
			"vloadunpackhd\t68(%[X0])%{uint8%},\t%%zmm0\n\t"
			"vloadunpackld\t4(%[X1])%{uint8%},\t%%zmm1\n\t"                     // x1->scales
			"vloadunpackhd\t68(%[X1])%{uint8%},\t%%zmm1\n\t"
			"vmovdqa32\t%[IDXA],\t%%zmm2\n\t"                                   // where the low bits of each output byte come from
			"vmovdqa32\t%[IDXB],\t%%zmm3\n\t"                                   // and where its top two bits come from
			"vpermd\t%%zmm0,\t%%zmm2,\t%%zmm8\n\t"
			"vpermd\t%%zmm0,\t%%zmm3,\t%%zmm9\n\t"
			"vpermd\t%%zmm1,\t%%zmm2,\t%%zmm10\n\t"
			"vpermd\t%%zmm1,\t%%zmm3,\t%%zmm11\n\t"
			"mov\t$0xF000,\t%%ecx\n\t"                                          // lanes 12-15: mins 4-7
			"kmov\t%%ecx,\t%%k3\n\t"
			"mov\t$0xF0F0,\t%%ecx\n\t"                                          // lanes 4-7 and 12-15: built from two parts
			"kmov\t%%ecx,\t%%k4\n\t"
			"vpbroadcastd\t%[MASK]%{uint8%},\t%%zmm12\n\t"                      // 0x0F
			"vpbroadcastd\t%[MASK6]%{uint8%},\t%%zmm13\n\t"                     // 0x3F
			"vpsrld\t$4,\t%%zmm8,\t%%zmm8%{%%k3%}\n\t"
			"vpsrld\t$4,\t%%zmm10,\t%%zmm10%{%%k3%}\n\t"
			"vpsrld\t$6,\t%%zmm9,\t%%zmm9\n\t"
			"vpsrld\t$6,\t%%zmm11,\t%%zmm11\n\t"
			"vpslld\t$4,\t%%zmm9,\t%%zmm9\n\t"
			"vpslld\t$4,\t%%zmm11,\t%%zmm11\n\t"
			"vpandd\t%%zmm13,\t%%zmm8,\t%%zmm14\n\t"
			"vpandd\t%%zmm13,\t%%zmm10,\t%%zmm15\n\t"
			"vpandd\t%%zmm12,\t%%zmm8,\t%%zmm14%{%%k4%}\n\t"
			"vpandd\t%%zmm12,\t%%zmm10,\t%%zmm15%{%%k4%}\n\t"
			"vpord\t%%zmm9,\t%%zmm14,\t%%zmm14%{%%k4%}\n\t"
			"vpord\t%%zmm11,\t%%zmm15,\t%%zmm15%{%%k4%}\n\t"
			"vmovdqa32\t%%zmm14%{uint8%},\t(%%r12)\n\t"                         // x0: scales in bytes 0-7, mins in 8-15
			"vmovdqa32\t%%zmm15%{uint8%},\t16(%%r12)\n\t"                       // x1: the same
			"vmovdqa32\t16(%[X0])%{uint8%},\t%%zmm4\n\t"                        // x0->qh, bytes 0-15
			"vmovdqa32\t32(%[X0])%{uint8%},\t%%zmm5\n\t"                        // x0->qh, bytes 16-31
			"vmovdqa32\t16(%[X1])%{uint8%},\t%%zmm6\n\t"                        // x1->qh
			"vmovdqa32\t32(%[X1])%{uint8%},\t%%zmm7\n\t"
			"vpxord\t%%zmm16,\t%%zmm16,\t%%zmm16\n\t"                              // the 16 sums: x0.y_c in zmm16+c, x1.y_c in zmm24+c
			"vpxord\t%%zmm17,\t%%zmm17,\t%%zmm17\n\t"
			"vpxord\t%%zmm18,\t%%zmm18,\t%%zmm18\n\t"
			"vpxord\t%%zmm19,\t%%zmm19,\t%%zmm19\n\t"
			"vpxord\t%%zmm20,\t%%zmm20,\t%%zmm20\n\t"
			"vpxord\t%%zmm21,\t%%zmm21,\t%%zmm21\n\t"
			"vpxord\t%%zmm22,\t%%zmm22,\t%%zmm22\n\t"
			"vpxord\t%%zmm23,\t%%zmm23,\t%%zmm23\n\t"
			"vpxord\t%%zmm24,\t%%zmm24,\t%%zmm24\n\t"
			"vpxord\t%%zmm25,\t%%zmm25,\t%%zmm25\n\t"
			"vpxord\t%%zmm26,\t%%zmm26,\t%%zmm26\n\t"
			"vpxord\t%%zmm27,\t%%zmm27,\t%%zmm27\n\t"
			"vpxord\t%%zmm28,\t%%zmm28,\t%%zmm28\n\t"
			"vpxord\t%%zmm29,\t%%zmm29,\t%%zmm29\n\t"
			"vpxord\t%%zmm30,\t%%zmm30,\t%%zmm30\n\t"
			"vpxord\t%%zmm31,\t%%zmm31,\t%%zmm31\n\t"
			"mov\t$0,\t%%ecx\n\t"
			"1:\n\t"                                                            // one pass: 64 values of x0 and x1, times 64 values of each of y0-y7
			"inc\t%%ecx\n\t"
			"vptestmd\t(%%r13)%{1to16%},\t%%zmm4,\t%%k1\n\t"                    // the 5th bits of values 0-31
			"vptestmd\t(%%r13)%{1to16%},\t%%zmm5,\t%%k2\n\t"
			"vptestmd\t(%%r13)%{1to16%},\t%%zmm6,\t%%k3\n\t"
			"vptestmd\t(%%r13)%{1to16%},\t%%zmm7,\t%%k4\n\t"
			"vmovdqa32\t(%%r8)%{uint8%},\t%%zmm0\n\t"                           // 16 bytes of x0 and x1, two 4 bit values each
			"vmovdqa32\t16(%%r8)%{uint8%},\t%%zmm1\n\t"
			"vmovdqa32\t(%%r9)%{uint8%},\t%%zmm2\n\t"
			"vmovdqa32\t16(%%r9)%{uint8%},\t%%zmm3\n\t"
			"vpandd\t%[LOW]%{1to16%},\t%%zmm0,\t%%zmm8\n\t"                     // low nibbles: values 0-31
			"vpandd\t%[LOW]%{1to16%},\t%%zmm1,\t%%zmm9\n\t"
			"vpandd\t%[LOW]%{1to16%},\t%%zmm2,\t%%zmm12\n\t"
			"vpandd\t%[LOW]%{1to16%},\t%%zmm3,\t%%zmm13\n\t"
			"vpord\t%[BIT5]%{1to16%},\t%%zmm8,\t%%zmm8%{%%k1%}\n\t"
			"vpord\t%[BIT5]%{1to16%},\t%%zmm9,\t%%zmm9%{%%k2%}\n\t"
			"vpord\t%[BIT5]%{1to16%},\t%%zmm12,\t%%zmm12%{%%k3%}\n\t"
			"vpord\t%[BIT5]%{1to16%},\t%%zmm13,\t%%zmm13%{%%k4%}\n\t"
			"vptestmd\t4(%%r13)%{1to16%},\t%%zmm4,\t%%k1\n\t"                   // the 5th bits of values 32-63
			"vptestmd\t4(%%r13)%{1to16%},\t%%zmm5,\t%%k2\n\t"
			"vptestmd\t4(%%r13)%{1to16%},\t%%zmm6,\t%%k3\n\t"
			"vptestmd\t4(%%r13)%{1to16%},\t%%zmm7,\t%%k4\n\t"
			"vpsrld\t$4,\t%%zmm0,\t%%zmm10\n\t"                                 // high nibbles: values 32-63
			"vpsrld\t$4,\t%%zmm1,\t%%zmm11\n\t"
			"vpsrld\t$4,\t%%zmm2,\t%%zmm14\n\t"
			"vpsrld\t$4,\t%%zmm3,\t%%zmm15\n\t"
			"vpord\t%[BIT5]%{1to16%},\t%%zmm10,\t%%zmm10%{%%k1%}\n\t"
			"vpord\t%[BIT5]%{1to16%},\t%%zmm11,\t%%zmm11%{%%k2%}\n\t"
			"vpord\t%[BIT5]%{1to16%},\t%%zmm14,\t%%zmm14%{%%k3%}\n\t"
			"vpord\t%[BIT5]%{1to16%},\t%%zmm15,\t%%zmm15%{%%k4%}\n\t"
			"vpbroadcastd\t(%%r12)%{uint8%},\t%%zmm0\n\t"                       // x0: scale of values 0-31
			"vpbroadcastd\t1(%%r12)%{uint8%},\t%%zmm1\n\t"                      // x0: scale of values 32-63
			"vpbroadcastd\t16(%%r12)%{uint8%},\t%%zmm2\n\t"                     // x1: the same
			"vpbroadcastd\t17(%%r12)%{uint8%},\t%%zmm3\n\t"
			"vpmulld\t%%zmm0,\t%%zmm8,\t%%zmm8\n\t"                             // scale once, for all eight columns
			"vpmulld\t%%zmm0,\t%%zmm9,\t%%zmm9\n\t"
			"vpmulld\t%%zmm1,\t%%zmm10,\t%%zmm10\n\t"
			"vpmulld\t%%zmm1,\t%%zmm11,\t%%zmm11\n\t"
			"vpmulld\t%%zmm2,\t%%zmm12,\t%%zmm12\n\t"
			"vpmulld\t%%zmm2,\t%%zmm13,\t%%zmm13\n\t"
			"vpmulld\t%%zmm3,\t%%zmm14,\t%%zmm14\n\t"
			"vpmulld\t%%zmm3,\t%%zmm15,\t%%zmm15\n\t"
			"vpmadd231d\t0(%%r10)%{sint8%},\t%%zmm8,\t%%zmm16\n\t"              // 64 multiply-adds, y straight from the packed copy: column c at c*256 + k*16
			"vpmadd231d\t0(%%r10)%{sint8%},\t%%zmm12,\t%%zmm24\n\t"
			"vpmadd231d\t256(%%r10)%{sint8%},\t%%zmm8,\t%%zmm17\n\t"
			"vpmadd231d\t256(%%r10)%{sint8%},\t%%zmm12,\t%%zmm25\n\t"
			"vpmadd231d\t512(%%r10)%{sint8%},\t%%zmm8,\t%%zmm18\n\t"
			"vpmadd231d\t512(%%r10)%{sint8%},\t%%zmm12,\t%%zmm26\n\t"
			"vpmadd231d\t768(%%r10)%{sint8%},\t%%zmm8,\t%%zmm19\n\t"
			"vpmadd231d\t768(%%r10)%{sint8%},\t%%zmm12,\t%%zmm27\n\t"
			"vpmadd231d\t1024(%%r10)%{sint8%},\t%%zmm8,\t%%zmm20\n\t"
			"vpmadd231d\t1024(%%r10)%{sint8%},\t%%zmm12,\t%%zmm28\n\t"
			"vpmadd231d\t1280(%%r10)%{sint8%},\t%%zmm8,\t%%zmm21\n\t"
			"vpmadd231d\t1280(%%r10)%{sint8%},\t%%zmm12,\t%%zmm29\n\t"
			"vpmadd231d\t1536(%%r10)%{sint8%},\t%%zmm8,\t%%zmm22\n\t"
			"vpmadd231d\t1536(%%r10)%{sint8%},\t%%zmm12,\t%%zmm30\n\t"
			"vpmadd231d\t1792(%%r10)%{sint8%},\t%%zmm8,\t%%zmm23\n\t"
			"vpmadd231d\t1792(%%r10)%{sint8%},\t%%zmm12,\t%%zmm31\n\t"
			"vpmadd231d\t16(%%r10)%{sint8%},\t%%zmm9,\t%%zmm16\n\t"
			"vpmadd231d\t16(%%r10)%{sint8%},\t%%zmm13,\t%%zmm24\n\t"
			"vpmadd231d\t272(%%r10)%{sint8%},\t%%zmm9,\t%%zmm17\n\t"
			"vpmadd231d\t272(%%r10)%{sint8%},\t%%zmm13,\t%%zmm25\n\t"
			"vpmadd231d\t528(%%r10)%{sint8%},\t%%zmm9,\t%%zmm18\n\t"
			"vpmadd231d\t528(%%r10)%{sint8%},\t%%zmm13,\t%%zmm26\n\t"
			"vpmadd231d\t784(%%r10)%{sint8%},\t%%zmm9,\t%%zmm19\n\t"
			"vpmadd231d\t784(%%r10)%{sint8%},\t%%zmm13,\t%%zmm27\n\t"
			"vpmadd231d\t1040(%%r10)%{sint8%},\t%%zmm9,\t%%zmm20\n\t"
			"vpmadd231d\t1040(%%r10)%{sint8%},\t%%zmm13,\t%%zmm28\n\t"
			"vpmadd231d\t1296(%%r10)%{sint8%},\t%%zmm9,\t%%zmm21\n\t"
			"vpmadd231d\t1296(%%r10)%{sint8%},\t%%zmm13,\t%%zmm29\n\t"
			"vpmadd231d\t1552(%%r10)%{sint8%},\t%%zmm9,\t%%zmm22\n\t"
			"vpmadd231d\t1552(%%r10)%{sint8%},\t%%zmm13,\t%%zmm30\n\t"
			"vpmadd231d\t1808(%%r10)%{sint8%},\t%%zmm9,\t%%zmm23\n\t"
			"vpmadd231d\t1808(%%r10)%{sint8%},\t%%zmm13,\t%%zmm31\n\t"
			"vpmadd231d\t32(%%r10)%{sint8%},\t%%zmm10,\t%%zmm16\n\t"
			"vpmadd231d\t32(%%r10)%{sint8%},\t%%zmm14,\t%%zmm24\n\t"
			"vpmadd231d\t288(%%r10)%{sint8%},\t%%zmm10,\t%%zmm17\n\t"
			"vpmadd231d\t288(%%r10)%{sint8%},\t%%zmm14,\t%%zmm25\n\t"
			"vpmadd231d\t544(%%r10)%{sint8%},\t%%zmm10,\t%%zmm18\n\t"
			"vpmadd231d\t544(%%r10)%{sint8%},\t%%zmm14,\t%%zmm26\n\t"
			"vpmadd231d\t800(%%r10)%{sint8%},\t%%zmm10,\t%%zmm19\n\t"
			"vpmadd231d\t800(%%r10)%{sint8%},\t%%zmm14,\t%%zmm27\n\t"
			"vpmadd231d\t1056(%%r10)%{sint8%},\t%%zmm10,\t%%zmm20\n\t"
			"vpmadd231d\t1056(%%r10)%{sint8%},\t%%zmm14,\t%%zmm28\n\t"
			"vpmadd231d\t1312(%%r10)%{sint8%},\t%%zmm10,\t%%zmm21\n\t"
			"vpmadd231d\t1312(%%r10)%{sint8%},\t%%zmm14,\t%%zmm29\n\t"
			"vpmadd231d\t1568(%%r10)%{sint8%},\t%%zmm10,\t%%zmm22\n\t"
			"vpmadd231d\t1568(%%r10)%{sint8%},\t%%zmm14,\t%%zmm30\n\t"
			"vpmadd231d\t1824(%%r10)%{sint8%},\t%%zmm10,\t%%zmm23\n\t"
			"vpmadd231d\t1824(%%r10)%{sint8%},\t%%zmm14,\t%%zmm31\n\t"
			"vpmadd231d\t48(%%r10)%{sint8%},\t%%zmm11,\t%%zmm16\n\t"
			"vpmadd231d\t48(%%r10)%{sint8%},\t%%zmm15,\t%%zmm24\n\t"
			"vpmadd231d\t304(%%r10)%{sint8%},\t%%zmm11,\t%%zmm17\n\t"
			"vpmadd231d\t304(%%r10)%{sint8%},\t%%zmm15,\t%%zmm25\n\t"
			"vpmadd231d\t560(%%r10)%{sint8%},\t%%zmm11,\t%%zmm18\n\t"
			"vpmadd231d\t560(%%r10)%{sint8%},\t%%zmm15,\t%%zmm26\n\t"
			"vpmadd231d\t816(%%r10)%{sint8%},\t%%zmm11,\t%%zmm19\n\t"
			"vpmadd231d\t816(%%r10)%{sint8%},\t%%zmm15,\t%%zmm27\n\t"
			"vpmadd231d\t1072(%%r10)%{sint8%},\t%%zmm11,\t%%zmm20\n\t"
			"vpmadd231d\t1072(%%r10)%{sint8%},\t%%zmm15,\t%%zmm28\n\t"
			"vpmadd231d\t1328(%%r10)%{sint8%},\t%%zmm11,\t%%zmm21\n\t"
			"vpmadd231d\t1328(%%r10)%{sint8%},\t%%zmm15,\t%%zmm29\n\t"
			"vpmadd231d\t1584(%%r10)%{sint8%},\t%%zmm11,\t%%zmm22\n\t"
			"vpmadd231d\t1584(%%r10)%{sint8%},\t%%zmm15,\t%%zmm30\n\t"
			"vpmadd231d\t1840(%%r10)%{sint8%},\t%%zmm11,\t%%zmm23\n\t"
			"vpmadd231d\t1840(%%r10)%{sint8%},\t%%zmm15,\t%%zmm31\n\t"
			"add\t$32,\t%%r8\n\t"
			"add\t$32,\t%%r9\n\t"
			"add\t$64,\t%%r10\n\t"
			"add\t$2,\t%%r12\n\t"
			"add\t$8,\t%%r13\n\t"
			"cmp\t$4,\t%%ecx\n\t"
			"jl\t1b\n\t"
			"lea\t1024(%[RES]),\t%%r12\n\t"                                     // back to the scratch: the mins are at 8(r12) and 24(r12)
			"vbroadcastss\t(%[X0])%{float16%},\t%%zmm4\n\t"                     // x0->d
			"vbroadcastss\t(%[X1])%{float16%},\t%%zmm5\n\t"                     // x1->d
			"vbroadcastss\t2(%[X0])%{float16%},\t%%zmm6\n\t"                    // x0->dmin
			"vbroadcastss\t2(%[X1])%{float16%},\t%%zmm7\n\t"                    // x1->dmin
			"mov\t$0x5555,\t%%ecx\n\t"                                          // the even lanes
			"kmov\t%%ecx,\t%%k1\n\t"
			"vpxord\t%%zmm8,\t%%zmm8,\t%%zmm8\n\t"                              // the odd lanes stay 0
			"vpxord\t%%zmm9,\t%%zmm9,\t%%zmm9\n\t"
			"vloadunpackld\t8(%%r12)%{uint8%},\t%%zmm8%{%%k1%}\n\t"             // x0: mins[k] in lane 2k
			"vloadunpackhd\t72(%%r12)%{uint8%},\t%%zmm8%{%%k1%}\n\t"
			"vloadunpackld\t24(%%r12)%{uint8%},\t%%zmm9%{%%k1%}\n\t"            // x1: the same
			"vloadunpackhd\t88(%%r12)%{uint8%},\t%%zmm9%{%%k1%}\n\t"
			"mov\t%[Y0],\t%%r11\n\t"                                            // r11: y_c, for its d (0) and bsums (260)
			"vbroadcastss\t(%%r11),\t%%zmm0\n\t"                                // column 0: res[0] (x0.y0) and res[1] (x1.y0)
			"vmulps\t%%zmm0,\t%%zmm4,\t%%zmm1\n\t"                              // x0->d * y->d
			"vmulps\t%%zmm0,\t%%zmm5,\t%%zmm2\n\t"
			"vmulps\t%%zmm0,\t%%zmm6,\t%%zmm3\n\t"                              // x0->dmin * y->d
			"vmulps\t%%zmm0,\t%%zmm7,\t%%zmm10\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm16,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm24,\t%%zmm12\n\t"
			"vmovaps\t0(%[RES]),\t%%zmm13\n\t"
			"vmovaps\t64(%[RES]),\t%%zmm14\n\t"
			"vfmadd231ps\t%%zmm1,\t%%zmm11,\t%%zmm13\n\t"
			"vfmadd231ps\t%%zmm2,\t%%zmm12,\t%%zmm14\n\t"
			"vloadunpackld\t260(%%r11)%{sint16%},\t%%zmm15\n\t"                 // y->bsums, 16 x int16 as int32
			"vloadunpackhd\t324(%%r11)%{sint16%},\t%%zmm15\n\t"
			"vpaddd\t%%zmm15%{cdab%},\t%%zmm15,\t%%zmm15\n\t"                   // lane 2k: bsums[2k] + bsums[2k+1]
			"vpmulld\t%%zmm8,\t%%zmm15,\t%%zmm11\n\t"
			"vpmulld\t%%zmm9,\t%%zmm15,\t%%zmm12\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm11,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm12,\t%%zmm12\n\t"
			"vfnmadd231ps\t%%zmm3,\t%%zmm11,\t%%zmm13\n\t"                      // res -= dmin * y->d * that
			"vfnmadd231ps\t%%zmm10,\t%%zmm12,\t%%zmm14\n\t"
			"vmovaps\t%%zmm13,\t0(%[RES])\n\t"
			"vmovaps\t%%zmm14,\t64(%[RES])\n\t"
			"add\t%[BY],\t%%r11\n\t"
			"vbroadcastss\t(%%r11),\t%%zmm0\n\t"                                // column 1: res[2] (x0.y1) and res[3] (x1.y1)
			"vmulps\t%%zmm0,\t%%zmm4,\t%%zmm1\n\t"
			"vmulps\t%%zmm0,\t%%zmm5,\t%%zmm2\n\t"
			"vmulps\t%%zmm0,\t%%zmm6,\t%%zmm3\n\t"
			"vmulps\t%%zmm0,\t%%zmm7,\t%%zmm10\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm17,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm25,\t%%zmm12\n\t"
			"vmovaps\t128(%[RES]),\t%%zmm13\n\t"
			"vmovaps\t192(%[RES]),\t%%zmm14\n\t"
			"vfmadd231ps\t%%zmm1,\t%%zmm11,\t%%zmm13\n\t"
			"vfmadd231ps\t%%zmm2,\t%%zmm12,\t%%zmm14\n\t"
			"vloadunpackld\t260(%%r11)%{sint16%},\t%%zmm15\n\t"
			"vloadunpackhd\t324(%%r11)%{sint16%},\t%%zmm15\n\t"
			"vpaddd\t%%zmm15%{cdab%},\t%%zmm15,\t%%zmm15\n\t"
			"vpmulld\t%%zmm8,\t%%zmm15,\t%%zmm11\n\t"
			"vpmulld\t%%zmm9,\t%%zmm15,\t%%zmm12\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm11,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm12,\t%%zmm12\n\t"
			"vfnmadd231ps\t%%zmm3,\t%%zmm11,\t%%zmm13\n\t"
			"vfnmadd231ps\t%%zmm10,\t%%zmm12,\t%%zmm14\n\t"
			"vmovaps\t%%zmm13,\t128(%[RES])\n\t"
			"vmovaps\t%%zmm14,\t192(%[RES])\n\t"
			"add\t%[BY],\t%%r11\n\t"
			"vbroadcastss\t(%%r11),\t%%zmm0\n\t"                                // column 2: res[4] (x0.y2) and res[5] (x1.y2)
			"vmulps\t%%zmm0,\t%%zmm4,\t%%zmm1\n\t"
			"vmulps\t%%zmm0,\t%%zmm5,\t%%zmm2\n\t"
			"vmulps\t%%zmm0,\t%%zmm6,\t%%zmm3\n\t"
			"vmulps\t%%zmm0,\t%%zmm7,\t%%zmm10\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm18,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm26,\t%%zmm12\n\t"
			"vmovaps\t256(%[RES]),\t%%zmm13\n\t"
			"vmovaps\t320(%[RES]),\t%%zmm14\n\t"
			"vfmadd231ps\t%%zmm1,\t%%zmm11,\t%%zmm13\n\t"
			"vfmadd231ps\t%%zmm2,\t%%zmm12,\t%%zmm14\n\t"
			"vloadunpackld\t260(%%r11)%{sint16%},\t%%zmm15\n\t"
			"vloadunpackhd\t324(%%r11)%{sint16%},\t%%zmm15\n\t"
			"vpaddd\t%%zmm15%{cdab%},\t%%zmm15,\t%%zmm15\n\t"
			"vpmulld\t%%zmm8,\t%%zmm15,\t%%zmm11\n\t"
			"vpmulld\t%%zmm9,\t%%zmm15,\t%%zmm12\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm11,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm12,\t%%zmm12\n\t"
			"vfnmadd231ps\t%%zmm3,\t%%zmm11,\t%%zmm13\n\t"
			"vfnmadd231ps\t%%zmm10,\t%%zmm12,\t%%zmm14\n\t"
			"vmovaps\t%%zmm13,\t256(%[RES])\n\t"
			"vmovaps\t%%zmm14,\t320(%[RES])\n\t"
			"add\t%[BY],\t%%r11\n\t"
			"vbroadcastss\t(%%r11),\t%%zmm0\n\t"                                // column 3: res[6] (x0.y3) and res[7] (x1.y3)
			"vmulps\t%%zmm0,\t%%zmm4,\t%%zmm1\n\t"
			"vmulps\t%%zmm0,\t%%zmm5,\t%%zmm2\n\t"
			"vmulps\t%%zmm0,\t%%zmm6,\t%%zmm3\n\t"
			"vmulps\t%%zmm0,\t%%zmm7,\t%%zmm10\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm19,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm27,\t%%zmm12\n\t"
			"vmovaps\t384(%[RES]),\t%%zmm13\n\t"
			"vmovaps\t448(%[RES]),\t%%zmm14\n\t"
			"vfmadd231ps\t%%zmm1,\t%%zmm11,\t%%zmm13\n\t"
			"vfmadd231ps\t%%zmm2,\t%%zmm12,\t%%zmm14\n\t"
			"vloadunpackld\t260(%%r11)%{sint16%},\t%%zmm15\n\t"
			"vloadunpackhd\t324(%%r11)%{sint16%},\t%%zmm15\n\t"
			"vpaddd\t%%zmm15%{cdab%},\t%%zmm15,\t%%zmm15\n\t"
			"vpmulld\t%%zmm8,\t%%zmm15,\t%%zmm11\n\t"
			"vpmulld\t%%zmm9,\t%%zmm15,\t%%zmm12\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm11,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm12,\t%%zmm12\n\t"
			"vfnmadd231ps\t%%zmm3,\t%%zmm11,\t%%zmm13\n\t"
			"vfnmadd231ps\t%%zmm10,\t%%zmm12,\t%%zmm14\n\t"
			"vmovaps\t%%zmm13,\t384(%[RES])\n\t"
			"vmovaps\t%%zmm14,\t448(%[RES])\n\t"
			"add\t%[BY],\t%%r11\n\t"
			"vbroadcastss\t(%%r11),\t%%zmm0\n\t"                                // column 4: res[8] (x0.y4) and res[9] (x1.y4)
			"vmulps\t%%zmm0,\t%%zmm4,\t%%zmm1\n\t"
			"vmulps\t%%zmm0,\t%%zmm5,\t%%zmm2\n\t"
			"vmulps\t%%zmm0,\t%%zmm6,\t%%zmm3\n\t"
			"vmulps\t%%zmm0,\t%%zmm7,\t%%zmm10\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm20,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm28,\t%%zmm12\n\t"
			"vmovaps\t512(%[RES]),\t%%zmm13\n\t"
			"vmovaps\t576(%[RES]),\t%%zmm14\n\t"
			"vfmadd231ps\t%%zmm1,\t%%zmm11,\t%%zmm13\n\t"
			"vfmadd231ps\t%%zmm2,\t%%zmm12,\t%%zmm14\n\t"
			"vloadunpackld\t260(%%r11)%{sint16%},\t%%zmm15\n\t"
			"vloadunpackhd\t324(%%r11)%{sint16%},\t%%zmm15\n\t"
			"vpaddd\t%%zmm15%{cdab%},\t%%zmm15,\t%%zmm15\n\t"
			"vpmulld\t%%zmm8,\t%%zmm15,\t%%zmm11\n\t"
			"vpmulld\t%%zmm9,\t%%zmm15,\t%%zmm12\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm11,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm12,\t%%zmm12\n\t"
			"vfnmadd231ps\t%%zmm3,\t%%zmm11,\t%%zmm13\n\t"
			"vfnmadd231ps\t%%zmm10,\t%%zmm12,\t%%zmm14\n\t"
			"vmovaps\t%%zmm13,\t512(%[RES])\n\t"
			"vmovaps\t%%zmm14,\t576(%[RES])\n\t"
			"add\t%[BY],\t%%r11\n\t"
			"vbroadcastss\t(%%r11),\t%%zmm0\n\t"                                // column 5: res[10] (x0.y5) and res[11] (x1.y5)
			"vmulps\t%%zmm0,\t%%zmm4,\t%%zmm1\n\t"
			"vmulps\t%%zmm0,\t%%zmm5,\t%%zmm2\n\t"
			"vmulps\t%%zmm0,\t%%zmm6,\t%%zmm3\n\t"
			"vmulps\t%%zmm0,\t%%zmm7,\t%%zmm10\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm21,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm29,\t%%zmm12\n\t"
			"vmovaps\t640(%[RES]),\t%%zmm13\n\t"
			"vmovaps\t704(%[RES]),\t%%zmm14\n\t"
			"vfmadd231ps\t%%zmm1,\t%%zmm11,\t%%zmm13\n\t"
			"vfmadd231ps\t%%zmm2,\t%%zmm12,\t%%zmm14\n\t"
			"vloadunpackld\t260(%%r11)%{sint16%},\t%%zmm15\n\t"
			"vloadunpackhd\t324(%%r11)%{sint16%},\t%%zmm15\n\t"
			"vpaddd\t%%zmm15%{cdab%},\t%%zmm15,\t%%zmm15\n\t"
			"vpmulld\t%%zmm8,\t%%zmm15,\t%%zmm11\n\t"
			"vpmulld\t%%zmm9,\t%%zmm15,\t%%zmm12\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm11,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm12,\t%%zmm12\n\t"
			"vfnmadd231ps\t%%zmm3,\t%%zmm11,\t%%zmm13\n\t"
			"vfnmadd231ps\t%%zmm10,\t%%zmm12,\t%%zmm14\n\t"
			"vmovaps\t%%zmm13,\t640(%[RES])\n\t"
			"vmovaps\t%%zmm14,\t704(%[RES])\n\t"
			"add\t%[BY],\t%%r11\n\t"
			"vbroadcastss\t(%%r11),\t%%zmm0\n\t"                                // column 6: res[12] (x0.y6) and res[13] (x1.y6)
			"vmulps\t%%zmm0,\t%%zmm4,\t%%zmm1\n\t"
			"vmulps\t%%zmm0,\t%%zmm5,\t%%zmm2\n\t"
			"vmulps\t%%zmm0,\t%%zmm6,\t%%zmm3\n\t"
			"vmulps\t%%zmm0,\t%%zmm7,\t%%zmm10\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm22,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm30,\t%%zmm12\n\t"
			"vmovaps\t768(%[RES]),\t%%zmm13\n\t"
			"vmovaps\t832(%[RES]),\t%%zmm14\n\t"
			"vfmadd231ps\t%%zmm1,\t%%zmm11,\t%%zmm13\n\t"
			"vfmadd231ps\t%%zmm2,\t%%zmm12,\t%%zmm14\n\t"
			"vloadunpackld\t260(%%r11)%{sint16%},\t%%zmm15\n\t"
			"vloadunpackhd\t324(%%r11)%{sint16%},\t%%zmm15\n\t"
			"vpaddd\t%%zmm15%{cdab%},\t%%zmm15,\t%%zmm15\n\t"
			"vpmulld\t%%zmm8,\t%%zmm15,\t%%zmm11\n\t"
			"vpmulld\t%%zmm9,\t%%zmm15,\t%%zmm12\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm11,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm12,\t%%zmm12\n\t"
			"vfnmadd231ps\t%%zmm3,\t%%zmm11,\t%%zmm13\n\t"
			"vfnmadd231ps\t%%zmm10,\t%%zmm12,\t%%zmm14\n\t"
			"vmovaps\t%%zmm13,\t768(%[RES])\n\t"
			"vmovaps\t%%zmm14,\t832(%[RES])\n\t"
			"add\t%[BY],\t%%r11\n\t"
			"vbroadcastss\t(%%r11),\t%%zmm0\n\t"                                // column 7: res[14] (x0.y7) and res[15] (x1.y7)
			"vmulps\t%%zmm0,\t%%zmm4,\t%%zmm1\n\t"
			"vmulps\t%%zmm0,\t%%zmm5,\t%%zmm2\n\t"
			"vmulps\t%%zmm0,\t%%zmm6,\t%%zmm3\n\t"
			"vmulps\t%%zmm0,\t%%zmm7,\t%%zmm10\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm23,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm31,\t%%zmm12\n\t"
			"vmovaps\t896(%[RES]),\t%%zmm13\n\t"
			"vmovaps\t960(%[RES]),\t%%zmm14\n\t"
			"vfmadd231ps\t%%zmm1,\t%%zmm11,\t%%zmm13\n\t"
			"vfmadd231ps\t%%zmm2,\t%%zmm12,\t%%zmm14\n\t"
			"vloadunpackld\t260(%%r11)%{sint16%},\t%%zmm15\n\t"
			"vloadunpackhd\t324(%%r11)%{sint16%},\t%%zmm15\n\t"
			"vpaddd\t%%zmm15%{cdab%},\t%%zmm15,\t%%zmm15\n\t"
			"vpmulld\t%%zmm8,\t%%zmm15,\t%%zmm11\n\t"
			"vpmulld\t%%zmm9,\t%%zmm15,\t%%zmm12\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm11,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm12,\t%%zmm12\n\t"
			"vfnmadd231ps\t%%zmm3,\t%%zmm11,\t%%zmm13\n\t"
			"vfnmadd231ps\t%%zmm10,\t%%zmm12,\t%%zmm14\n\t"
			"vmovaps\t%%zmm13,\t896(%[RES])\n\t"
			"vmovaps\t%%zmm14,\t960(%[RES])\n\t"
			:
			: [X0]    "r" (x0),
			  [X1]    "r" (x1),
			  [Y0]    "r" (y0),
			  [BY]    "r" (by),
			  [YQ]    "r" (yq),
			  [RES]   "r" (res),
			  [MASK]  "m" (mask4),
			  [MASK6] "m" (mask6),
			  [LOW]   "m" (low32),
			  [BIT5]  "m" (bit532),
			  [BITS]  "m" (bits),
			  [IDXA]  "m" (idxA),
			  [IDXB]  "m" (idxB)
			: "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7",
			  "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15",
			  "zmm16", "zmm17", "zmm18", "zmm19", "zmm20", "zmm21", "zmm22", "zmm23",
			  "zmm24", "zmm25", "zmm26", "zmm27", "zmm28", "zmm29", "zmm30", "zmm31",
			  "k1", "k2", "k3", "k4", "cc", "ecx", "r8", "r9", "r10", "r11", "r12", "r13", "memory");
}

// Copy the 8 bit values (qs) of eight Q8_K columns (by bytes apart) into yq, 64 byte aligned:
// super-block b of column c at yq + b*2048 + c*256.
void ggml_knc_pack_q8_K_qs_8(const void * vy, size_t by, int nb, void * yq);
void ggml_knc_pack_q8_K_qs_8(const void * vy, size_t by, int nb, void * yq)
{
  for (int c = 0; c < 8; ++c) {
    const uint8_t * src = (const uint8_t *) vy + c * by + offsetof(block_q8_K, qs);
    uint8_t *       dst = (uint8_t *) yq + c * 256;
    for (int b = 0; b < nb; ++b, src += sizeof(block_q8_K), dst += 2048) {
      __asm__ __volatile__ (
			    GGML_KNC_PACK_PF
			    "vloadunpackld\t(%[S]),\t%%zmm0\n\t"
			    "vloadunpackhd\t64(%[S]),\t%%zmm0\n\t"
			    "vloadunpackld\t64(%[S]),\t%%zmm1\n\t"
			    "vloadunpackhd\t128(%[S]),\t%%zmm1\n\t"
			    "vloadunpackld\t128(%[S]),\t%%zmm2\n\t"
			    "vloadunpackhd\t192(%[S]),\t%%zmm2\n\t"
			    "vloadunpackld\t192(%[S]),\t%%zmm3\n\t"
			    "vloadunpackhd\t256(%[S]),\t%%zmm3\n\t"
			    "vmovdqa32\t%%zmm0,\t(%[D])\n\t"
			    "vmovdqa32\t%%zmm1,\t64(%[D])\n\t"
			    "vmovdqa32\t%%zmm2,\t128(%[D])\n\t"
			    "vmovdqa32\t%%zmm3,\t192(%[D])\n\t"
			    :
			    : [S] "r" (src),
			      [D] "r" (dst)
			    : "zmm0", "zmm1", "zmm2", "zmm3", "memory");
    }
  }
}

// Two rows of Q5_K (bx bytes apart) times eight columns of Q8_K (by bytes apart), with the columns' 8 bit
// values taken from yq (packed by ggml_knc_pack_q8_K_qs_8): s[c*bs + r] = x_r . y_c.
// Bit-identical to two calls of ggml_vec_dot_q5_K_q8_K_2x4a.
// The 2x8a block kernel with its 4 passes unrolled: fixed offsets instead of the pass counter and the five
// pointer steps. The same arithmetic in the same order as GGML_Q5K_Q8K_BLOCK_FMA_2x8A, so bit-identical to it;
// 2.3% fewer cycles per block in qh2x8.
void GGML_Q5K_Q8K_BLOCK_FMA_2x8A_U (const block_q5_K * x0, const block_q5_K * x1, const block_q8_K * y0, size_t by, const uint8_t * yq, float32x16_t * res);
__attribute__((noinline))
void GGML_Q5K_Q8K_BLOCK_FMA_2x8A_U (const block_q5_K * x0, const block_q5_K * x1, const block_q8_K * y0, size_t by, const uint8_t * yq, float32x16_t * res)
{
  static const uint8_t mask4 = 0x0F;
  static const uint8_t mask6 = 0x3F;
  static const int32_t low32  = 0x0F;
  static const int32_t bit532 = 0x10;
  static const int32_t bits[8] __attribute__((aligned(64))) = { 1, 2, 4, 8, 16, 32, 64, 128 };
  static const int32_t idxA[16] __attribute__((aligned(64))) = { 0, 1, 2, 3,  8, 9, 10, 11,  4, 5, 6, 7,  8, 9, 10, 11 };
  static const int32_t idxB[16] __attribute__((aligned(64))) = { 0, 0, 0, 0,  0, 1, 2, 3,    0, 0, 0, 0,  4, 5, 6, 7 };

  __asm__ __volatile__ (
			"vprefetch0\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L1) "(%[X0])\n\t"
			"vprefetch0\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L1) "+64(%[X0])\n\t"
			"vprefetch0\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L1) "+128(%[X0])\n\t"
			"vprefetch0\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L1) "(%[X1])\n\t"
			"vprefetch0\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L1) "+64(%[X1])\n\t"
			"vprefetch0\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L1) "+128(%[X1])\n\t"
			"vprefetch1\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L2) "(%[X0])\n\t"
			"vprefetch1\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L2) "+64(%[X0])\n\t"
			"vprefetch1\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L2) "+128(%[X0])\n\t"
			"vprefetch1\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L2) "(%[X1])\n\t"
			"vprefetch1\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L2) "+64(%[X1])\n\t"
			"vprefetch1\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L2) "+128(%[X1])\n\t"
			"lea\t48(%[X0]),\t%%r8\n\t"                                         // r8:  x0->qs
			"lea\t48(%[X1]),\t%%r9\n\t"                                         // r9:  x1->qs
			"mov\t%[YQ],\t%%r10\n\t"                                            // r10: the 8 bit values of y0-y7, packed and aligned
			"lea\t1024(%[RES]),\t%%r12\n\t"                                     // r12: the unpacked scales and mins (scratch after res[15])
			"lea\t%[BITS],\t%%r13\n\t"                                          // r13: the qh bit of this half pass
			"vloadunpackld\t4(%[X0])%{uint8%},\t%%zmm0\n\t"                     // x0->scales, one byte per lane
			"vloadunpackhd\t68(%[X0])%{uint8%},\t%%zmm0\n\t"
			"vloadunpackld\t4(%[X1])%{uint8%},\t%%zmm1\n\t"                     // x1->scales
			"vloadunpackhd\t68(%[X1])%{uint8%},\t%%zmm1\n\t"
			"vmovdqa32\t%[IDXA],\t%%zmm2\n\t"                                   // where the low bits of each output byte come from
			"vmovdqa32\t%[IDXB],\t%%zmm3\n\t"                                   // and where its top two bits come from
			"vpermd\t%%zmm0,\t%%zmm2,\t%%zmm8\n\t"
			"vpermd\t%%zmm0,\t%%zmm3,\t%%zmm9\n\t"
			"vpermd\t%%zmm1,\t%%zmm2,\t%%zmm10\n\t"
			"vpermd\t%%zmm1,\t%%zmm3,\t%%zmm11\n\t"
			"mov\t$0xF000,\t%%ecx\n\t"                                          // lanes 12-15: mins 4-7
			"kmov\t%%ecx,\t%%k3\n\t"
			"mov\t$0xF0F0,\t%%ecx\n\t"                                          // lanes 4-7 and 12-15: built from two parts
			"kmov\t%%ecx,\t%%k4\n\t"
			"vpbroadcastd\t%[MASK]%{uint8%},\t%%zmm12\n\t"                      // 0x0F
			"vpbroadcastd\t%[MASK6]%{uint8%},\t%%zmm13\n\t"                     // 0x3F
			"vpsrld\t$4,\t%%zmm8,\t%%zmm8%{%%k3%}\n\t"
			"vpsrld\t$4,\t%%zmm10,\t%%zmm10%{%%k3%}\n\t"
			"vpsrld\t$6,\t%%zmm9,\t%%zmm9\n\t"
			"vpsrld\t$6,\t%%zmm11,\t%%zmm11\n\t"
			"vpslld\t$4,\t%%zmm9,\t%%zmm9\n\t"
			"vpslld\t$4,\t%%zmm11,\t%%zmm11\n\t"
			"vpandd\t%%zmm13,\t%%zmm8,\t%%zmm14\n\t"
			"vpandd\t%%zmm13,\t%%zmm10,\t%%zmm15\n\t"
			"vpandd\t%%zmm12,\t%%zmm8,\t%%zmm14%{%%k4%}\n\t"
			"vpandd\t%%zmm12,\t%%zmm10,\t%%zmm15%{%%k4%}\n\t"
			"vpord\t%%zmm9,\t%%zmm14,\t%%zmm14%{%%k4%}\n\t"
			"vpord\t%%zmm11,\t%%zmm15,\t%%zmm15%{%%k4%}\n\t"
			"vmovdqa32\t%%zmm14%{uint8%},\t(%%r12)\n\t"                         // x0: scales in bytes 0-7, mins in 8-15
			"vmovdqa32\t%%zmm15%{uint8%},\t16(%%r12)\n\t"                       // x1: the same
			"vmovdqa32\t16(%[X0])%{uint8%},\t%%zmm4\n\t"                        // x0->qh, bytes 0-15
			"vmovdqa32\t32(%[X0])%{uint8%},\t%%zmm5\n\t"                        // x0->qh, bytes 16-31
			"vmovdqa32\t16(%[X1])%{uint8%},\t%%zmm6\n\t"                        // x1->qh
			"vmovdqa32\t32(%[X1])%{uint8%},\t%%zmm7\n\t"
			"vpxord\t%%zmm16,\t%%zmm16,\t%%zmm16\n\t"                              // the 16 sums: x0.y_c in zmm16+c, x1.y_c in zmm24+c
			"vpxord\t%%zmm17,\t%%zmm17,\t%%zmm17\n\t"
			"vpxord\t%%zmm18,\t%%zmm18,\t%%zmm18\n\t"
			"vpxord\t%%zmm19,\t%%zmm19,\t%%zmm19\n\t"
			"vpxord\t%%zmm20,\t%%zmm20,\t%%zmm20\n\t"
			"vpxord\t%%zmm21,\t%%zmm21,\t%%zmm21\n\t"
			"vpxord\t%%zmm22,\t%%zmm22,\t%%zmm22\n\t"
			"vpxord\t%%zmm23,\t%%zmm23,\t%%zmm23\n\t"
			"vpxord\t%%zmm24,\t%%zmm24,\t%%zmm24\n\t"
			"vpxord\t%%zmm25,\t%%zmm25,\t%%zmm25\n\t"
			"vpxord\t%%zmm26,\t%%zmm26,\t%%zmm26\n\t"
			"vpxord\t%%zmm27,\t%%zmm27,\t%%zmm27\n\t"
			"vpxord\t%%zmm28,\t%%zmm28,\t%%zmm28\n\t"
			"vpxord\t%%zmm29,\t%%zmm29,\t%%zmm29\n\t"
			"vpxord\t%%zmm30,\t%%zmm30,\t%%zmm30\n\t"
			"vpxord\t%%zmm31,\t%%zmm31,\t%%zmm31\n\t"
			"vptestmd\t0(%%r13)%{1to16%},\t%%zmm4,\t%%k1\n\t"                    // the 5th bits of values 0-31
			"vptestmd\t0(%%r13)%{1to16%},\t%%zmm5,\t%%k2\n\t"
			"vptestmd\t0(%%r13)%{1to16%},\t%%zmm6,\t%%k3\n\t"
			"vptestmd\t0(%%r13)%{1to16%},\t%%zmm7,\t%%k4\n\t"
			"vmovdqa32\t0(%%r8)%{uint8%},\t%%zmm0\n\t"                           // 16 bytes of x0 and x1, two 4 bit values each
			"vmovdqa32\t16(%%r8)%{uint8%},\t%%zmm1\n\t"
			"vmovdqa32\t0(%%r9)%{uint8%},\t%%zmm2\n\t"
			"vmovdqa32\t16(%%r9)%{uint8%},\t%%zmm3\n\t"
			"vpandd\t%[LOW]%{1to16%},\t%%zmm0,\t%%zmm8\n\t"                     // low nibbles: values 0-31
			"vpandd\t%[LOW]%{1to16%},\t%%zmm1,\t%%zmm9\n\t"
			"vpandd\t%[LOW]%{1to16%},\t%%zmm2,\t%%zmm12\n\t"
			"vpandd\t%[LOW]%{1to16%},\t%%zmm3,\t%%zmm13\n\t"
			"vpord\t%[BIT5]%{1to16%},\t%%zmm8,\t%%zmm8%{%%k1%}\n\t"
			"vpord\t%[BIT5]%{1to16%},\t%%zmm9,\t%%zmm9%{%%k2%}\n\t"
			"vpord\t%[BIT5]%{1to16%},\t%%zmm12,\t%%zmm12%{%%k3%}\n\t"
			"vpord\t%[BIT5]%{1to16%},\t%%zmm13,\t%%zmm13%{%%k4%}\n\t"
			"vptestmd\t4(%%r13)%{1to16%},\t%%zmm4,\t%%k1\n\t"                   // the 5th bits of values 32-63
			"vptestmd\t4(%%r13)%{1to16%},\t%%zmm5,\t%%k2\n\t"
			"vptestmd\t4(%%r13)%{1to16%},\t%%zmm6,\t%%k3\n\t"
			"vptestmd\t4(%%r13)%{1to16%},\t%%zmm7,\t%%k4\n\t"
			"vpsrld\t$4,\t%%zmm0,\t%%zmm10\n\t"                                 // high nibbles: values 32-63
			"vpsrld\t$4,\t%%zmm1,\t%%zmm11\n\t"
			"vpsrld\t$4,\t%%zmm2,\t%%zmm14\n\t"
			"vpsrld\t$4,\t%%zmm3,\t%%zmm15\n\t"
			"vpord\t%[BIT5]%{1to16%},\t%%zmm10,\t%%zmm10%{%%k1%}\n\t"
			"vpord\t%[BIT5]%{1to16%},\t%%zmm11,\t%%zmm11%{%%k2%}\n\t"
			"vpord\t%[BIT5]%{1to16%},\t%%zmm14,\t%%zmm14%{%%k3%}\n\t"
			"vpord\t%[BIT5]%{1to16%},\t%%zmm15,\t%%zmm15%{%%k4%}\n\t"
			"vpbroadcastd\t0(%%r12)%{uint8%},\t%%zmm0\n\t"                       // x0: scale of values 0-31
			"vpbroadcastd\t1(%%r12)%{uint8%},\t%%zmm1\n\t"                      // x0: scale of values 32-63
			"vpbroadcastd\t16(%%r12)%{uint8%},\t%%zmm2\n\t"                     // x1: the same
			"vpbroadcastd\t17(%%r12)%{uint8%},\t%%zmm3\n\t"
			"vpmulld\t%%zmm0,\t%%zmm8,\t%%zmm8\n\t"                             // scale once, for all eight columns
			"vpmulld\t%%zmm0,\t%%zmm9,\t%%zmm9\n\t"
			"vpmulld\t%%zmm1,\t%%zmm10,\t%%zmm10\n\t"
			"vpmulld\t%%zmm1,\t%%zmm11,\t%%zmm11\n\t"
			"vpmulld\t%%zmm2,\t%%zmm12,\t%%zmm12\n\t"
			"vpmulld\t%%zmm2,\t%%zmm13,\t%%zmm13\n\t"
			"vpmulld\t%%zmm3,\t%%zmm14,\t%%zmm14\n\t"
			"vpmulld\t%%zmm3,\t%%zmm15,\t%%zmm15\n\t"
			"vpmadd231d\t0(%%r10)%{sint8%},\t%%zmm8,\t%%zmm16\n\t"              // 64 multiply-adds, y straight from the packed copy: column c at c*256 + k*16
			"vpmadd231d\t0(%%r10)%{sint8%},\t%%zmm12,\t%%zmm24\n\t"
			"vpmadd231d\t256(%%r10)%{sint8%},\t%%zmm8,\t%%zmm17\n\t"
			"vpmadd231d\t256(%%r10)%{sint8%},\t%%zmm12,\t%%zmm25\n\t"
			"vpmadd231d\t512(%%r10)%{sint8%},\t%%zmm8,\t%%zmm18\n\t"
			"vpmadd231d\t512(%%r10)%{sint8%},\t%%zmm12,\t%%zmm26\n\t"
			"vpmadd231d\t768(%%r10)%{sint8%},\t%%zmm8,\t%%zmm19\n\t"
			"vpmadd231d\t768(%%r10)%{sint8%},\t%%zmm12,\t%%zmm27\n\t"
			"vpmadd231d\t1024(%%r10)%{sint8%},\t%%zmm8,\t%%zmm20\n\t"
			"vpmadd231d\t1024(%%r10)%{sint8%},\t%%zmm12,\t%%zmm28\n\t"
			"vpmadd231d\t1280(%%r10)%{sint8%},\t%%zmm8,\t%%zmm21\n\t"
			"vpmadd231d\t1280(%%r10)%{sint8%},\t%%zmm12,\t%%zmm29\n\t"
			"vpmadd231d\t1536(%%r10)%{sint8%},\t%%zmm8,\t%%zmm22\n\t"
			"vpmadd231d\t1536(%%r10)%{sint8%},\t%%zmm12,\t%%zmm30\n\t"
			"vpmadd231d\t1792(%%r10)%{sint8%},\t%%zmm8,\t%%zmm23\n\t"
			"vpmadd231d\t1792(%%r10)%{sint8%},\t%%zmm12,\t%%zmm31\n\t"
			"vpmadd231d\t16(%%r10)%{sint8%},\t%%zmm9,\t%%zmm16\n\t"
			"vpmadd231d\t16(%%r10)%{sint8%},\t%%zmm13,\t%%zmm24\n\t"
			"vpmadd231d\t272(%%r10)%{sint8%},\t%%zmm9,\t%%zmm17\n\t"
			"vpmadd231d\t272(%%r10)%{sint8%},\t%%zmm13,\t%%zmm25\n\t"
			"vpmadd231d\t528(%%r10)%{sint8%},\t%%zmm9,\t%%zmm18\n\t"
			"vpmadd231d\t528(%%r10)%{sint8%},\t%%zmm13,\t%%zmm26\n\t"
			"vpmadd231d\t784(%%r10)%{sint8%},\t%%zmm9,\t%%zmm19\n\t"
			"vpmadd231d\t784(%%r10)%{sint8%},\t%%zmm13,\t%%zmm27\n\t"
			"vpmadd231d\t1040(%%r10)%{sint8%},\t%%zmm9,\t%%zmm20\n\t"
			"vpmadd231d\t1040(%%r10)%{sint8%},\t%%zmm13,\t%%zmm28\n\t"
			"vpmadd231d\t1296(%%r10)%{sint8%},\t%%zmm9,\t%%zmm21\n\t"
			"vpmadd231d\t1296(%%r10)%{sint8%},\t%%zmm13,\t%%zmm29\n\t"
			"vpmadd231d\t1552(%%r10)%{sint8%},\t%%zmm9,\t%%zmm22\n\t"
			"vpmadd231d\t1552(%%r10)%{sint8%},\t%%zmm13,\t%%zmm30\n\t"
			"vpmadd231d\t1808(%%r10)%{sint8%},\t%%zmm9,\t%%zmm23\n\t"
			"vpmadd231d\t1808(%%r10)%{sint8%},\t%%zmm13,\t%%zmm31\n\t"
			"vpmadd231d\t32(%%r10)%{sint8%},\t%%zmm10,\t%%zmm16\n\t"
			"vpmadd231d\t32(%%r10)%{sint8%},\t%%zmm14,\t%%zmm24\n\t"
			"vpmadd231d\t288(%%r10)%{sint8%},\t%%zmm10,\t%%zmm17\n\t"
			"vpmadd231d\t288(%%r10)%{sint8%},\t%%zmm14,\t%%zmm25\n\t"
			"vpmadd231d\t544(%%r10)%{sint8%},\t%%zmm10,\t%%zmm18\n\t"
			"vpmadd231d\t544(%%r10)%{sint8%},\t%%zmm14,\t%%zmm26\n\t"
			"vpmadd231d\t800(%%r10)%{sint8%},\t%%zmm10,\t%%zmm19\n\t"
			"vpmadd231d\t800(%%r10)%{sint8%},\t%%zmm14,\t%%zmm27\n\t"
			"vpmadd231d\t1056(%%r10)%{sint8%},\t%%zmm10,\t%%zmm20\n\t"
			"vpmadd231d\t1056(%%r10)%{sint8%},\t%%zmm14,\t%%zmm28\n\t"
			"vpmadd231d\t1312(%%r10)%{sint8%},\t%%zmm10,\t%%zmm21\n\t"
			"vpmadd231d\t1312(%%r10)%{sint8%},\t%%zmm14,\t%%zmm29\n\t"
			"vpmadd231d\t1568(%%r10)%{sint8%},\t%%zmm10,\t%%zmm22\n\t"
			"vpmadd231d\t1568(%%r10)%{sint8%},\t%%zmm14,\t%%zmm30\n\t"
			"vpmadd231d\t1824(%%r10)%{sint8%},\t%%zmm10,\t%%zmm23\n\t"
			"vpmadd231d\t1824(%%r10)%{sint8%},\t%%zmm14,\t%%zmm31\n\t"
			"vpmadd231d\t48(%%r10)%{sint8%},\t%%zmm11,\t%%zmm16\n\t"
			"vpmadd231d\t48(%%r10)%{sint8%},\t%%zmm15,\t%%zmm24\n\t"
			"vpmadd231d\t304(%%r10)%{sint8%},\t%%zmm11,\t%%zmm17\n\t"
			"vpmadd231d\t304(%%r10)%{sint8%},\t%%zmm15,\t%%zmm25\n\t"
			"vpmadd231d\t560(%%r10)%{sint8%},\t%%zmm11,\t%%zmm18\n\t"
			"vpmadd231d\t560(%%r10)%{sint8%},\t%%zmm15,\t%%zmm26\n\t"
			"vpmadd231d\t816(%%r10)%{sint8%},\t%%zmm11,\t%%zmm19\n\t"
			"vpmadd231d\t816(%%r10)%{sint8%},\t%%zmm15,\t%%zmm27\n\t"
			"vpmadd231d\t1072(%%r10)%{sint8%},\t%%zmm11,\t%%zmm20\n\t"
			"vpmadd231d\t1072(%%r10)%{sint8%},\t%%zmm15,\t%%zmm28\n\t"
			"vpmadd231d\t1328(%%r10)%{sint8%},\t%%zmm11,\t%%zmm21\n\t"
			"vpmadd231d\t1328(%%r10)%{sint8%},\t%%zmm15,\t%%zmm29\n\t"
			"vpmadd231d\t1584(%%r10)%{sint8%},\t%%zmm11,\t%%zmm22\n\t"
			"vpmadd231d\t1584(%%r10)%{sint8%},\t%%zmm15,\t%%zmm30\n\t"
			"vpmadd231d\t1840(%%r10)%{sint8%},\t%%zmm11,\t%%zmm23\n\t"
			"vpmadd231d\t1840(%%r10)%{sint8%},\t%%zmm15,\t%%zmm31\n\t"
			"vptestmd\t8(%%r13)%{1to16%},\t%%zmm4,\t%%k1\n\t"                    // the 5th bits of values 0-31
			"vptestmd\t8(%%r13)%{1to16%},\t%%zmm5,\t%%k2\n\t"
			"vptestmd\t8(%%r13)%{1to16%},\t%%zmm6,\t%%k3\n\t"
			"vptestmd\t8(%%r13)%{1to16%},\t%%zmm7,\t%%k4\n\t"
			"vmovdqa32\t32(%%r8)%{uint8%},\t%%zmm0\n\t"                           // 16 bytes of x0 and x1, two 4 bit values each
			"vmovdqa32\t48(%%r8)%{uint8%},\t%%zmm1\n\t"
			"vmovdqa32\t32(%%r9)%{uint8%},\t%%zmm2\n\t"
			"vmovdqa32\t48(%%r9)%{uint8%},\t%%zmm3\n\t"
			"vpandd\t%[LOW]%{1to16%},\t%%zmm0,\t%%zmm8\n\t"                     // low nibbles: values 0-31
			"vpandd\t%[LOW]%{1to16%},\t%%zmm1,\t%%zmm9\n\t"
			"vpandd\t%[LOW]%{1to16%},\t%%zmm2,\t%%zmm12\n\t"
			"vpandd\t%[LOW]%{1to16%},\t%%zmm3,\t%%zmm13\n\t"
			"vpord\t%[BIT5]%{1to16%},\t%%zmm8,\t%%zmm8%{%%k1%}\n\t"
			"vpord\t%[BIT5]%{1to16%},\t%%zmm9,\t%%zmm9%{%%k2%}\n\t"
			"vpord\t%[BIT5]%{1to16%},\t%%zmm12,\t%%zmm12%{%%k3%}\n\t"
			"vpord\t%[BIT5]%{1to16%},\t%%zmm13,\t%%zmm13%{%%k4%}\n\t"
			"vptestmd\t12(%%r13)%{1to16%},\t%%zmm4,\t%%k1\n\t"                   // the 5th bits of values 32-63
			"vptestmd\t12(%%r13)%{1to16%},\t%%zmm5,\t%%k2\n\t"
			"vptestmd\t12(%%r13)%{1to16%},\t%%zmm6,\t%%k3\n\t"
			"vptestmd\t12(%%r13)%{1to16%},\t%%zmm7,\t%%k4\n\t"
			"vpsrld\t$4,\t%%zmm0,\t%%zmm10\n\t"                                 // high nibbles: values 32-63
			"vpsrld\t$4,\t%%zmm1,\t%%zmm11\n\t"
			"vpsrld\t$4,\t%%zmm2,\t%%zmm14\n\t"
			"vpsrld\t$4,\t%%zmm3,\t%%zmm15\n\t"
			"vpord\t%[BIT5]%{1to16%},\t%%zmm10,\t%%zmm10%{%%k1%}\n\t"
			"vpord\t%[BIT5]%{1to16%},\t%%zmm11,\t%%zmm11%{%%k2%}\n\t"
			"vpord\t%[BIT5]%{1to16%},\t%%zmm14,\t%%zmm14%{%%k3%}\n\t"
			"vpord\t%[BIT5]%{1to16%},\t%%zmm15,\t%%zmm15%{%%k4%}\n\t"
			"vpbroadcastd\t2(%%r12)%{uint8%},\t%%zmm0\n\t"                       // x0: scale of values 0-31
			"vpbroadcastd\t3(%%r12)%{uint8%},\t%%zmm1\n\t"                      // x0: scale of values 32-63
			"vpbroadcastd\t18(%%r12)%{uint8%},\t%%zmm2\n\t"                     // x1: the same
			"vpbroadcastd\t19(%%r12)%{uint8%},\t%%zmm3\n\t"
			"vpmulld\t%%zmm0,\t%%zmm8,\t%%zmm8\n\t"                             // scale once, for all eight columns
			"vpmulld\t%%zmm0,\t%%zmm9,\t%%zmm9\n\t"
			"vpmulld\t%%zmm1,\t%%zmm10,\t%%zmm10\n\t"
			"vpmulld\t%%zmm1,\t%%zmm11,\t%%zmm11\n\t"
			"vpmulld\t%%zmm2,\t%%zmm12,\t%%zmm12\n\t"
			"vpmulld\t%%zmm2,\t%%zmm13,\t%%zmm13\n\t"
			"vpmulld\t%%zmm3,\t%%zmm14,\t%%zmm14\n\t"
			"vpmulld\t%%zmm3,\t%%zmm15,\t%%zmm15\n\t"
			"vpmadd231d\t64(%%r10)%{sint8%},\t%%zmm8,\t%%zmm16\n\t"              // 64 multiply-adds, y straight from the packed copy: column c at c*256 + k*16
			"vpmadd231d\t64(%%r10)%{sint8%},\t%%zmm12,\t%%zmm24\n\t"
			"vpmadd231d\t320(%%r10)%{sint8%},\t%%zmm8,\t%%zmm17\n\t"
			"vpmadd231d\t320(%%r10)%{sint8%},\t%%zmm12,\t%%zmm25\n\t"
			"vpmadd231d\t576(%%r10)%{sint8%},\t%%zmm8,\t%%zmm18\n\t"
			"vpmadd231d\t576(%%r10)%{sint8%},\t%%zmm12,\t%%zmm26\n\t"
			"vpmadd231d\t832(%%r10)%{sint8%},\t%%zmm8,\t%%zmm19\n\t"
			"vpmadd231d\t832(%%r10)%{sint8%},\t%%zmm12,\t%%zmm27\n\t"
			"vpmadd231d\t1088(%%r10)%{sint8%},\t%%zmm8,\t%%zmm20\n\t"
			"vpmadd231d\t1088(%%r10)%{sint8%},\t%%zmm12,\t%%zmm28\n\t"
			"vpmadd231d\t1344(%%r10)%{sint8%},\t%%zmm8,\t%%zmm21\n\t"
			"vpmadd231d\t1344(%%r10)%{sint8%},\t%%zmm12,\t%%zmm29\n\t"
			"vpmadd231d\t1600(%%r10)%{sint8%},\t%%zmm8,\t%%zmm22\n\t"
			"vpmadd231d\t1600(%%r10)%{sint8%},\t%%zmm12,\t%%zmm30\n\t"
			"vpmadd231d\t1856(%%r10)%{sint8%},\t%%zmm8,\t%%zmm23\n\t"
			"vpmadd231d\t1856(%%r10)%{sint8%},\t%%zmm12,\t%%zmm31\n\t"
			"vpmadd231d\t80(%%r10)%{sint8%},\t%%zmm9,\t%%zmm16\n\t"
			"vpmadd231d\t80(%%r10)%{sint8%},\t%%zmm13,\t%%zmm24\n\t"
			"vpmadd231d\t336(%%r10)%{sint8%},\t%%zmm9,\t%%zmm17\n\t"
			"vpmadd231d\t336(%%r10)%{sint8%},\t%%zmm13,\t%%zmm25\n\t"
			"vpmadd231d\t592(%%r10)%{sint8%},\t%%zmm9,\t%%zmm18\n\t"
			"vpmadd231d\t592(%%r10)%{sint8%},\t%%zmm13,\t%%zmm26\n\t"
			"vpmadd231d\t848(%%r10)%{sint8%},\t%%zmm9,\t%%zmm19\n\t"
			"vpmadd231d\t848(%%r10)%{sint8%},\t%%zmm13,\t%%zmm27\n\t"
			"vpmadd231d\t1104(%%r10)%{sint8%},\t%%zmm9,\t%%zmm20\n\t"
			"vpmadd231d\t1104(%%r10)%{sint8%},\t%%zmm13,\t%%zmm28\n\t"
			"vpmadd231d\t1360(%%r10)%{sint8%},\t%%zmm9,\t%%zmm21\n\t"
			"vpmadd231d\t1360(%%r10)%{sint8%},\t%%zmm13,\t%%zmm29\n\t"
			"vpmadd231d\t1616(%%r10)%{sint8%},\t%%zmm9,\t%%zmm22\n\t"
			"vpmadd231d\t1616(%%r10)%{sint8%},\t%%zmm13,\t%%zmm30\n\t"
			"vpmadd231d\t1872(%%r10)%{sint8%},\t%%zmm9,\t%%zmm23\n\t"
			"vpmadd231d\t1872(%%r10)%{sint8%},\t%%zmm13,\t%%zmm31\n\t"
			"vpmadd231d\t96(%%r10)%{sint8%},\t%%zmm10,\t%%zmm16\n\t"
			"vpmadd231d\t96(%%r10)%{sint8%},\t%%zmm14,\t%%zmm24\n\t"
			"vpmadd231d\t352(%%r10)%{sint8%},\t%%zmm10,\t%%zmm17\n\t"
			"vpmadd231d\t352(%%r10)%{sint8%},\t%%zmm14,\t%%zmm25\n\t"
			"vpmadd231d\t608(%%r10)%{sint8%},\t%%zmm10,\t%%zmm18\n\t"
			"vpmadd231d\t608(%%r10)%{sint8%},\t%%zmm14,\t%%zmm26\n\t"
			"vpmadd231d\t864(%%r10)%{sint8%},\t%%zmm10,\t%%zmm19\n\t"
			"vpmadd231d\t864(%%r10)%{sint8%},\t%%zmm14,\t%%zmm27\n\t"
			"vpmadd231d\t1120(%%r10)%{sint8%},\t%%zmm10,\t%%zmm20\n\t"
			"vpmadd231d\t1120(%%r10)%{sint8%},\t%%zmm14,\t%%zmm28\n\t"
			"vpmadd231d\t1376(%%r10)%{sint8%},\t%%zmm10,\t%%zmm21\n\t"
			"vpmadd231d\t1376(%%r10)%{sint8%},\t%%zmm14,\t%%zmm29\n\t"
			"vpmadd231d\t1632(%%r10)%{sint8%},\t%%zmm10,\t%%zmm22\n\t"
			"vpmadd231d\t1632(%%r10)%{sint8%},\t%%zmm14,\t%%zmm30\n\t"
			"vpmadd231d\t1888(%%r10)%{sint8%},\t%%zmm10,\t%%zmm23\n\t"
			"vpmadd231d\t1888(%%r10)%{sint8%},\t%%zmm14,\t%%zmm31\n\t"
			"vpmadd231d\t112(%%r10)%{sint8%},\t%%zmm11,\t%%zmm16\n\t"
			"vpmadd231d\t112(%%r10)%{sint8%},\t%%zmm15,\t%%zmm24\n\t"
			"vpmadd231d\t368(%%r10)%{sint8%},\t%%zmm11,\t%%zmm17\n\t"
			"vpmadd231d\t368(%%r10)%{sint8%},\t%%zmm15,\t%%zmm25\n\t"
			"vpmadd231d\t624(%%r10)%{sint8%},\t%%zmm11,\t%%zmm18\n\t"
			"vpmadd231d\t624(%%r10)%{sint8%},\t%%zmm15,\t%%zmm26\n\t"
			"vpmadd231d\t880(%%r10)%{sint8%},\t%%zmm11,\t%%zmm19\n\t"
			"vpmadd231d\t880(%%r10)%{sint8%},\t%%zmm15,\t%%zmm27\n\t"
			"vpmadd231d\t1136(%%r10)%{sint8%},\t%%zmm11,\t%%zmm20\n\t"
			"vpmadd231d\t1136(%%r10)%{sint8%},\t%%zmm15,\t%%zmm28\n\t"
			"vpmadd231d\t1392(%%r10)%{sint8%},\t%%zmm11,\t%%zmm21\n\t"
			"vpmadd231d\t1392(%%r10)%{sint8%},\t%%zmm15,\t%%zmm29\n\t"
			"vpmadd231d\t1648(%%r10)%{sint8%},\t%%zmm11,\t%%zmm22\n\t"
			"vpmadd231d\t1648(%%r10)%{sint8%},\t%%zmm15,\t%%zmm30\n\t"
			"vpmadd231d\t1904(%%r10)%{sint8%},\t%%zmm11,\t%%zmm23\n\t"
			"vpmadd231d\t1904(%%r10)%{sint8%},\t%%zmm15,\t%%zmm31\n\t"
			"vptestmd\t16(%%r13)%{1to16%},\t%%zmm4,\t%%k1\n\t"                    // the 5th bits of values 0-31
			"vptestmd\t16(%%r13)%{1to16%},\t%%zmm5,\t%%k2\n\t"
			"vptestmd\t16(%%r13)%{1to16%},\t%%zmm6,\t%%k3\n\t"
			"vptestmd\t16(%%r13)%{1to16%},\t%%zmm7,\t%%k4\n\t"
			"vmovdqa32\t64(%%r8)%{uint8%},\t%%zmm0\n\t"                           // 16 bytes of x0 and x1, two 4 bit values each
			"vmovdqa32\t80(%%r8)%{uint8%},\t%%zmm1\n\t"
			"vmovdqa32\t64(%%r9)%{uint8%},\t%%zmm2\n\t"
			"vmovdqa32\t80(%%r9)%{uint8%},\t%%zmm3\n\t"
			"vpandd\t%[LOW]%{1to16%},\t%%zmm0,\t%%zmm8\n\t"                     // low nibbles: values 0-31
			"vpandd\t%[LOW]%{1to16%},\t%%zmm1,\t%%zmm9\n\t"
			"vpandd\t%[LOW]%{1to16%},\t%%zmm2,\t%%zmm12\n\t"
			"vpandd\t%[LOW]%{1to16%},\t%%zmm3,\t%%zmm13\n\t"
			"vpord\t%[BIT5]%{1to16%},\t%%zmm8,\t%%zmm8%{%%k1%}\n\t"
			"vpord\t%[BIT5]%{1to16%},\t%%zmm9,\t%%zmm9%{%%k2%}\n\t"
			"vpord\t%[BIT5]%{1to16%},\t%%zmm12,\t%%zmm12%{%%k3%}\n\t"
			"vpord\t%[BIT5]%{1to16%},\t%%zmm13,\t%%zmm13%{%%k4%}\n\t"
			"vptestmd\t20(%%r13)%{1to16%},\t%%zmm4,\t%%k1\n\t"                   // the 5th bits of values 32-63
			"vptestmd\t20(%%r13)%{1to16%},\t%%zmm5,\t%%k2\n\t"
			"vptestmd\t20(%%r13)%{1to16%},\t%%zmm6,\t%%k3\n\t"
			"vptestmd\t20(%%r13)%{1to16%},\t%%zmm7,\t%%k4\n\t"
			"vpsrld\t$4,\t%%zmm0,\t%%zmm10\n\t"                                 // high nibbles: values 32-63
			"vpsrld\t$4,\t%%zmm1,\t%%zmm11\n\t"
			"vpsrld\t$4,\t%%zmm2,\t%%zmm14\n\t"
			"vpsrld\t$4,\t%%zmm3,\t%%zmm15\n\t"
			"vpord\t%[BIT5]%{1to16%},\t%%zmm10,\t%%zmm10%{%%k1%}\n\t"
			"vpord\t%[BIT5]%{1to16%},\t%%zmm11,\t%%zmm11%{%%k2%}\n\t"
			"vpord\t%[BIT5]%{1to16%},\t%%zmm14,\t%%zmm14%{%%k3%}\n\t"
			"vpord\t%[BIT5]%{1to16%},\t%%zmm15,\t%%zmm15%{%%k4%}\n\t"
			"vpbroadcastd\t4(%%r12)%{uint8%},\t%%zmm0\n\t"                       // x0: scale of values 0-31
			"vpbroadcastd\t5(%%r12)%{uint8%},\t%%zmm1\n\t"                      // x0: scale of values 32-63
			"vpbroadcastd\t20(%%r12)%{uint8%},\t%%zmm2\n\t"                     // x1: the same
			"vpbroadcastd\t21(%%r12)%{uint8%},\t%%zmm3\n\t"
			"vpmulld\t%%zmm0,\t%%zmm8,\t%%zmm8\n\t"                             // scale once, for all eight columns
			"vpmulld\t%%zmm0,\t%%zmm9,\t%%zmm9\n\t"
			"vpmulld\t%%zmm1,\t%%zmm10,\t%%zmm10\n\t"
			"vpmulld\t%%zmm1,\t%%zmm11,\t%%zmm11\n\t"
			"vpmulld\t%%zmm2,\t%%zmm12,\t%%zmm12\n\t"
			"vpmulld\t%%zmm2,\t%%zmm13,\t%%zmm13\n\t"
			"vpmulld\t%%zmm3,\t%%zmm14,\t%%zmm14\n\t"
			"vpmulld\t%%zmm3,\t%%zmm15,\t%%zmm15\n\t"
			"vpmadd231d\t128(%%r10)%{sint8%},\t%%zmm8,\t%%zmm16\n\t"              // 64 multiply-adds, y straight from the packed copy: column c at c*256 + k*16
			"vpmadd231d\t128(%%r10)%{sint8%},\t%%zmm12,\t%%zmm24\n\t"
			"vpmadd231d\t384(%%r10)%{sint8%},\t%%zmm8,\t%%zmm17\n\t"
			"vpmadd231d\t384(%%r10)%{sint8%},\t%%zmm12,\t%%zmm25\n\t"
			"vpmadd231d\t640(%%r10)%{sint8%},\t%%zmm8,\t%%zmm18\n\t"
			"vpmadd231d\t640(%%r10)%{sint8%},\t%%zmm12,\t%%zmm26\n\t"
			"vpmadd231d\t896(%%r10)%{sint8%},\t%%zmm8,\t%%zmm19\n\t"
			"vpmadd231d\t896(%%r10)%{sint8%},\t%%zmm12,\t%%zmm27\n\t"
			"vpmadd231d\t1152(%%r10)%{sint8%},\t%%zmm8,\t%%zmm20\n\t"
			"vpmadd231d\t1152(%%r10)%{sint8%},\t%%zmm12,\t%%zmm28\n\t"
			"vpmadd231d\t1408(%%r10)%{sint8%},\t%%zmm8,\t%%zmm21\n\t"
			"vpmadd231d\t1408(%%r10)%{sint8%},\t%%zmm12,\t%%zmm29\n\t"
			"vpmadd231d\t1664(%%r10)%{sint8%},\t%%zmm8,\t%%zmm22\n\t"
			"vpmadd231d\t1664(%%r10)%{sint8%},\t%%zmm12,\t%%zmm30\n\t"
			"vpmadd231d\t1920(%%r10)%{sint8%},\t%%zmm8,\t%%zmm23\n\t"
			"vpmadd231d\t1920(%%r10)%{sint8%},\t%%zmm12,\t%%zmm31\n\t"
			"vpmadd231d\t144(%%r10)%{sint8%},\t%%zmm9,\t%%zmm16\n\t"
			"vpmadd231d\t144(%%r10)%{sint8%},\t%%zmm13,\t%%zmm24\n\t"
			"vpmadd231d\t400(%%r10)%{sint8%},\t%%zmm9,\t%%zmm17\n\t"
			"vpmadd231d\t400(%%r10)%{sint8%},\t%%zmm13,\t%%zmm25\n\t"
			"vpmadd231d\t656(%%r10)%{sint8%},\t%%zmm9,\t%%zmm18\n\t"
			"vpmadd231d\t656(%%r10)%{sint8%},\t%%zmm13,\t%%zmm26\n\t"
			"vpmadd231d\t912(%%r10)%{sint8%},\t%%zmm9,\t%%zmm19\n\t"
			"vpmadd231d\t912(%%r10)%{sint8%},\t%%zmm13,\t%%zmm27\n\t"
			"vpmadd231d\t1168(%%r10)%{sint8%},\t%%zmm9,\t%%zmm20\n\t"
			"vpmadd231d\t1168(%%r10)%{sint8%},\t%%zmm13,\t%%zmm28\n\t"
			"vpmadd231d\t1424(%%r10)%{sint8%},\t%%zmm9,\t%%zmm21\n\t"
			"vpmadd231d\t1424(%%r10)%{sint8%},\t%%zmm13,\t%%zmm29\n\t"
			"vpmadd231d\t1680(%%r10)%{sint8%},\t%%zmm9,\t%%zmm22\n\t"
			"vpmadd231d\t1680(%%r10)%{sint8%},\t%%zmm13,\t%%zmm30\n\t"
			"vpmadd231d\t1936(%%r10)%{sint8%},\t%%zmm9,\t%%zmm23\n\t"
			"vpmadd231d\t1936(%%r10)%{sint8%},\t%%zmm13,\t%%zmm31\n\t"
			"vpmadd231d\t160(%%r10)%{sint8%},\t%%zmm10,\t%%zmm16\n\t"
			"vpmadd231d\t160(%%r10)%{sint8%},\t%%zmm14,\t%%zmm24\n\t"
			"vpmadd231d\t416(%%r10)%{sint8%},\t%%zmm10,\t%%zmm17\n\t"
			"vpmadd231d\t416(%%r10)%{sint8%},\t%%zmm14,\t%%zmm25\n\t"
			"vpmadd231d\t672(%%r10)%{sint8%},\t%%zmm10,\t%%zmm18\n\t"
			"vpmadd231d\t672(%%r10)%{sint8%},\t%%zmm14,\t%%zmm26\n\t"
			"vpmadd231d\t928(%%r10)%{sint8%},\t%%zmm10,\t%%zmm19\n\t"
			"vpmadd231d\t928(%%r10)%{sint8%},\t%%zmm14,\t%%zmm27\n\t"
			"vpmadd231d\t1184(%%r10)%{sint8%},\t%%zmm10,\t%%zmm20\n\t"
			"vpmadd231d\t1184(%%r10)%{sint8%},\t%%zmm14,\t%%zmm28\n\t"
			"vpmadd231d\t1440(%%r10)%{sint8%},\t%%zmm10,\t%%zmm21\n\t"
			"vpmadd231d\t1440(%%r10)%{sint8%},\t%%zmm14,\t%%zmm29\n\t"
			"vpmadd231d\t1696(%%r10)%{sint8%},\t%%zmm10,\t%%zmm22\n\t"
			"vpmadd231d\t1696(%%r10)%{sint8%},\t%%zmm14,\t%%zmm30\n\t"
			"vpmadd231d\t1952(%%r10)%{sint8%},\t%%zmm10,\t%%zmm23\n\t"
			"vpmadd231d\t1952(%%r10)%{sint8%},\t%%zmm14,\t%%zmm31\n\t"
			"vpmadd231d\t176(%%r10)%{sint8%},\t%%zmm11,\t%%zmm16\n\t"
			"vpmadd231d\t176(%%r10)%{sint8%},\t%%zmm15,\t%%zmm24\n\t"
			"vpmadd231d\t432(%%r10)%{sint8%},\t%%zmm11,\t%%zmm17\n\t"
			"vpmadd231d\t432(%%r10)%{sint8%},\t%%zmm15,\t%%zmm25\n\t"
			"vpmadd231d\t688(%%r10)%{sint8%},\t%%zmm11,\t%%zmm18\n\t"
			"vpmadd231d\t688(%%r10)%{sint8%},\t%%zmm15,\t%%zmm26\n\t"
			"vpmadd231d\t944(%%r10)%{sint8%},\t%%zmm11,\t%%zmm19\n\t"
			"vpmadd231d\t944(%%r10)%{sint8%},\t%%zmm15,\t%%zmm27\n\t"
			"vpmadd231d\t1200(%%r10)%{sint8%},\t%%zmm11,\t%%zmm20\n\t"
			"vpmadd231d\t1200(%%r10)%{sint8%},\t%%zmm15,\t%%zmm28\n\t"
			"vpmadd231d\t1456(%%r10)%{sint8%},\t%%zmm11,\t%%zmm21\n\t"
			"vpmadd231d\t1456(%%r10)%{sint8%},\t%%zmm15,\t%%zmm29\n\t"
			"vpmadd231d\t1712(%%r10)%{sint8%},\t%%zmm11,\t%%zmm22\n\t"
			"vpmadd231d\t1712(%%r10)%{sint8%},\t%%zmm15,\t%%zmm30\n\t"
			"vpmadd231d\t1968(%%r10)%{sint8%},\t%%zmm11,\t%%zmm23\n\t"
			"vpmadd231d\t1968(%%r10)%{sint8%},\t%%zmm15,\t%%zmm31\n\t"
			"vptestmd\t24(%%r13)%{1to16%},\t%%zmm4,\t%%k1\n\t"                    // the 5th bits of values 0-31
			"vptestmd\t24(%%r13)%{1to16%},\t%%zmm5,\t%%k2\n\t"
			"vptestmd\t24(%%r13)%{1to16%},\t%%zmm6,\t%%k3\n\t"
			"vptestmd\t24(%%r13)%{1to16%},\t%%zmm7,\t%%k4\n\t"
			"vmovdqa32\t96(%%r8)%{uint8%},\t%%zmm0\n\t"                           // 16 bytes of x0 and x1, two 4 bit values each
			"vmovdqa32\t112(%%r8)%{uint8%},\t%%zmm1\n\t"
			"vmovdqa32\t96(%%r9)%{uint8%},\t%%zmm2\n\t"
			"vmovdqa32\t112(%%r9)%{uint8%},\t%%zmm3\n\t"
			"vpandd\t%[LOW]%{1to16%},\t%%zmm0,\t%%zmm8\n\t"                     // low nibbles: values 0-31
			"vpandd\t%[LOW]%{1to16%},\t%%zmm1,\t%%zmm9\n\t"
			"vpandd\t%[LOW]%{1to16%},\t%%zmm2,\t%%zmm12\n\t"
			"vpandd\t%[LOW]%{1to16%},\t%%zmm3,\t%%zmm13\n\t"
			"vpord\t%[BIT5]%{1to16%},\t%%zmm8,\t%%zmm8%{%%k1%}\n\t"
			"vpord\t%[BIT5]%{1to16%},\t%%zmm9,\t%%zmm9%{%%k2%}\n\t"
			"vpord\t%[BIT5]%{1to16%},\t%%zmm12,\t%%zmm12%{%%k3%}\n\t"
			"vpord\t%[BIT5]%{1to16%},\t%%zmm13,\t%%zmm13%{%%k4%}\n\t"
			"vptestmd\t28(%%r13)%{1to16%},\t%%zmm4,\t%%k1\n\t"                   // the 5th bits of values 32-63
			"vptestmd\t28(%%r13)%{1to16%},\t%%zmm5,\t%%k2\n\t"
			"vptestmd\t28(%%r13)%{1to16%},\t%%zmm6,\t%%k3\n\t"
			"vptestmd\t28(%%r13)%{1to16%},\t%%zmm7,\t%%k4\n\t"
			"vpsrld\t$4,\t%%zmm0,\t%%zmm10\n\t"                                 // high nibbles: values 32-63
			"vpsrld\t$4,\t%%zmm1,\t%%zmm11\n\t"
			"vpsrld\t$4,\t%%zmm2,\t%%zmm14\n\t"
			"vpsrld\t$4,\t%%zmm3,\t%%zmm15\n\t"
			"vpord\t%[BIT5]%{1to16%},\t%%zmm10,\t%%zmm10%{%%k1%}\n\t"
			"vpord\t%[BIT5]%{1to16%},\t%%zmm11,\t%%zmm11%{%%k2%}\n\t"
			"vpord\t%[BIT5]%{1to16%},\t%%zmm14,\t%%zmm14%{%%k3%}\n\t"
			"vpord\t%[BIT5]%{1to16%},\t%%zmm15,\t%%zmm15%{%%k4%}\n\t"
			"vpbroadcastd\t6(%%r12)%{uint8%},\t%%zmm0\n\t"                       // x0: scale of values 0-31
			"vpbroadcastd\t7(%%r12)%{uint8%},\t%%zmm1\n\t"                      // x0: scale of values 32-63
			"vpbroadcastd\t22(%%r12)%{uint8%},\t%%zmm2\n\t"                     // x1: the same
			"vpbroadcastd\t23(%%r12)%{uint8%},\t%%zmm3\n\t"
			"vpmulld\t%%zmm0,\t%%zmm8,\t%%zmm8\n\t"                             // scale once, for all eight columns
			"vpmulld\t%%zmm0,\t%%zmm9,\t%%zmm9\n\t"
			"vpmulld\t%%zmm1,\t%%zmm10,\t%%zmm10\n\t"
			"vpmulld\t%%zmm1,\t%%zmm11,\t%%zmm11\n\t"
			"vpmulld\t%%zmm2,\t%%zmm12,\t%%zmm12\n\t"
			"vpmulld\t%%zmm2,\t%%zmm13,\t%%zmm13\n\t"
			"vpmulld\t%%zmm3,\t%%zmm14,\t%%zmm14\n\t"
			"vpmulld\t%%zmm3,\t%%zmm15,\t%%zmm15\n\t"
			"vpmadd231d\t192(%%r10)%{sint8%},\t%%zmm8,\t%%zmm16\n\t"              // 64 multiply-adds, y straight from the packed copy: column c at c*256 + k*16
			"vpmadd231d\t192(%%r10)%{sint8%},\t%%zmm12,\t%%zmm24\n\t"
			"vpmadd231d\t448(%%r10)%{sint8%},\t%%zmm8,\t%%zmm17\n\t"
			"vpmadd231d\t448(%%r10)%{sint8%},\t%%zmm12,\t%%zmm25\n\t"
			"vpmadd231d\t704(%%r10)%{sint8%},\t%%zmm8,\t%%zmm18\n\t"
			"vpmadd231d\t704(%%r10)%{sint8%},\t%%zmm12,\t%%zmm26\n\t"
			"vpmadd231d\t960(%%r10)%{sint8%},\t%%zmm8,\t%%zmm19\n\t"
			"vpmadd231d\t960(%%r10)%{sint8%},\t%%zmm12,\t%%zmm27\n\t"
			"vpmadd231d\t1216(%%r10)%{sint8%},\t%%zmm8,\t%%zmm20\n\t"
			"vpmadd231d\t1216(%%r10)%{sint8%},\t%%zmm12,\t%%zmm28\n\t"
			"vpmadd231d\t1472(%%r10)%{sint8%},\t%%zmm8,\t%%zmm21\n\t"
			"vpmadd231d\t1472(%%r10)%{sint8%},\t%%zmm12,\t%%zmm29\n\t"
			"vpmadd231d\t1728(%%r10)%{sint8%},\t%%zmm8,\t%%zmm22\n\t"
			"vpmadd231d\t1728(%%r10)%{sint8%},\t%%zmm12,\t%%zmm30\n\t"
			"vpmadd231d\t1984(%%r10)%{sint8%},\t%%zmm8,\t%%zmm23\n\t"
			"vpmadd231d\t1984(%%r10)%{sint8%},\t%%zmm12,\t%%zmm31\n\t"
			"vpmadd231d\t208(%%r10)%{sint8%},\t%%zmm9,\t%%zmm16\n\t"
			"vpmadd231d\t208(%%r10)%{sint8%},\t%%zmm13,\t%%zmm24\n\t"
			"vpmadd231d\t464(%%r10)%{sint8%},\t%%zmm9,\t%%zmm17\n\t"
			"vpmadd231d\t464(%%r10)%{sint8%},\t%%zmm13,\t%%zmm25\n\t"
			"vpmadd231d\t720(%%r10)%{sint8%},\t%%zmm9,\t%%zmm18\n\t"
			"vpmadd231d\t720(%%r10)%{sint8%},\t%%zmm13,\t%%zmm26\n\t"
			"vpmadd231d\t976(%%r10)%{sint8%},\t%%zmm9,\t%%zmm19\n\t"
			"vpmadd231d\t976(%%r10)%{sint8%},\t%%zmm13,\t%%zmm27\n\t"
			"vpmadd231d\t1232(%%r10)%{sint8%},\t%%zmm9,\t%%zmm20\n\t"
			"vpmadd231d\t1232(%%r10)%{sint8%},\t%%zmm13,\t%%zmm28\n\t"
			"vpmadd231d\t1488(%%r10)%{sint8%},\t%%zmm9,\t%%zmm21\n\t"
			"vpmadd231d\t1488(%%r10)%{sint8%},\t%%zmm13,\t%%zmm29\n\t"
			"vpmadd231d\t1744(%%r10)%{sint8%},\t%%zmm9,\t%%zmm22\n\t"
			"vpmadd231d\t1744(%%r10)%{sint8%},\t%%zmm13,\t%%zmm30\n\t"
			"vpmadd231d\t2000(%%r10)%{sint8%},\t%%zmm9,\t%%zmm23\n\t"
			"vpmadd231d\t2000(%%r10)%{sint8%},\t%%zmm13,\t%%zmm31\n\t"
			"vpmadd231d\t224(%%r10)%{sint8%},\t%%zmm10,\t%%zmm16\n\t"
			"vpmadd231d\t224(%%r10)%{sint8%},\t%%zmm14,\t%%zmm24\n\t"
			"vpmadd231d\t480(%%r10)%{sint8%},\t%%zmm10,\t%%zmm17\n\t"
			"vpmadd231d\t480(%%r10)%{sint8%},\t%%zmm14,\t%%zmm25\n\t"
			"vpmadd231d\t736(%%r10)%{sint8%},\t%%zmm10,\t%%zmm18\n\t"
			"vpmadd231d\t736(%%r10)%{sint8%},\t%%zmm14,\t%%zmm26\n\t"
			"vpmadd231d\t992(%%r10)%{sint8%},\t%%zmm10,\t%%zmm19\n\t"
			"vpmadd231d\t992(%%r10)%{sint8%},\t%%zmm14,\t%%zmm27\n\t"
			"vpmadd231d\t1248(%%r10)%{sint8%},\t%%zmm10,\t%%zmm20\n\t"
			"vpmadd231d\t1248(%%r10)%{sint8%},\t%%zmm14,\t%%zmm28\n\t"
			"vpmadd231d\t1504(%%r10)%{sint8%},\t%%zmm10,\t%%zmm21\n\t"
			"vpmadd231d\t1504(%%r10)%{sint8%},\t%%zmm14,\t%%zmm29\n\t"
			"vpmadd231d\t1760(%%r10)%{sint8%},\t%%zmm10,\t%%zmm22\n\t"
			"vpmadd231d\t1760(%%r10)%{sint8%},\t%%zmm14,\t%%zmm30\n\t"
			"vpmadd231d\t2016(%%r10)%{sint8%},\t%%zmm10,\t%%zmm23\n\t"
			"vpmadd231d\t2016(%%r10)%{sint8%},\t%%zmm14,\t%%zmm31\n\t"
			"vpmadd231d\t240(%%r10)%{sint8%},\t%%zmm11,\t%%zmm16\n\t"
			"vpmadd231d\t240(%%r10)%{sint8%},\t%%zmm15,\t%%zmm24\n\t"
			"vpmadd231d\t496(%%r10)%{sint8%},\t%%zmm11,\t%%zmm17\n\t"
			"vpmadd231d\t496(%%r10)%{sint8%},\t%%zmm15,\t%%zmm25\n\t"
			"vpmadd231d\t752(%%r10)%{sint8%},\t%%zmm11,\t%%zmm18\n\t"
			"vpmadd231d\t752(%%r10)%{sint8%},\t%%zmm15,\t%%zmm26\n\t"
			"vpmadd231d\t1008(%%r10)%{sint8%},\t%%zmm11,\t%%zmm19\n\t"
			"vpmadd231d\t1008(%%r10)%{sint8%},\t%%zmm15,\t%%zmm27\n\t"
			"vpmadd231d\t1264(%%r10)%{sint8%},\t%%zmm11,\t%%zmm20\n\t"
			"vpmadd231d\t1264(%%r10)%{sint8%},\t%%zmm15,\t%%zmm28\n\t"
			"vpmadd231d\t1520(%%r10)%{sint8%},\t%%zmm11,\t%%zmm21\n\t"
			"vpmadd231d\t1520(%%r10)%{sint8%},\t%%zmm15,\t%%zmm29\n\t"
			"vpmadd231d\t1776(%%r10)%{sint8%},\t%%zmm11,\t%%zmm22\n\t"
			"vpmadd231d\t1776(%%r10)%{sint8%},\t%%zmm15,\t%%zmm30\n\t"
			"vpmadd231d\t2032(%%r10)%{sint8%},\t%%zmm11,\t%%zmm23\n\t"
			"vpmadd231d\t2032(%%r10)%{sint8%},\t%%zmm15,\t%%zmm31\n\t"
			"lea\t1024(%[RES]),\t%%r12\n\t"                                     // back to the scratch: the mins are at 8(r12) and 24(r12)
			"vbroadcastss\t(%[X0])%{float16%},\t%%zmm4\n\t"                     // x0->d
			"vbroadcastss\t(%[X1])%{float16%},\t%%zmm5\n\t"                     // x1->d
			"vbroadcastss\t2(%[X0])%{float16%},\t%%zmm6\n\t"                    // x0->dmin
			"vbroadcastss\t2(%[X1])%{float16%},\t%%zmm7\n\t"                    // x1->dmin
			"mov\t$0x5555,\t%%ecx\n\t"                                          // the even lanes
			"kmov\t%%ecx,\t%%k1\n\t"
			"vpxord\t%%zmm8,\t%%zmm8,\t%%zmm8\n\t"                              // the odd lanes stay 0
			"vpxord\t%%zmm9,\t%%zmm9,\t%%zmm9\n\t"
			"vloadunpackld\t8(%%r12)%{uint8%},\t%%zmm8%{%%k1%}\n\t"             // x0: mins[k] in lane 2k
			"vloadunpackhd\t72(%%r12)%{uint8%},\t%%zmm8%{%%k1%}\n\t"
			"vloadunpackld\t24(%%r12)%{uint8%},\t%%zmm9%{%%k1%}\n\t"            // x1: the same
			"vloadunpackhd\t88(%%r12)%{uint8%},\t%%zmm9%{%%k1%}\n\t"
			"mov\t%[Y0],\t%%r11\n\t"                                            // r11: y_c, for its d (0) and bsums (260)
			"vbroadcastss\t(%%r11),\t%%zmm0\n\t"                                // column 0: res[0] (x0.y0) and res[1] (x1.y0)
			"vmulps\t%%zmm0,\t%%zmm4,\t%%zmm1\n\t"                              // x0->d * y->d
			"vmulps\t%%zmm0,\t%%zmm5,\t%%zmm2\n\t"
			"vmulps\t%%zmm0,\t%%zmm6,\t%%zmm3\n\t"                              // x0->dmin * y->d
			"vmulps\t%%zmm0,\t%%zmm7,\t%%zmm10\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm16,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm24,\t%%zmm12\n\t"
			"vmovaps\t0(%[RES]),\t%%zmm13\n\t"
			"vmovaps\t64(%[RES]),\t%%zmm14\n\t"
			"vfmadd231ps\t%%zmm1,\t%%zmm11,\t%%zmm13\n\t"
			"vfmadd231ps\t%%zmm2,\t%%zmm12,\t%%zmm14\n\t"
			"vloadunpackld\t260(%%r11)%{sint16%},\t%%zmm15\n\t"                 // y->bsums, 16 x int16 as int32
			"vloadunpackhd\t324(%%r11)%{sint16%},\t%%zmm15\n\t"
			"vpaddd\t%%zmm15%{cdab%},\t%%zmm15,\t%%zmm15\n\t"                   // lane 2k: bsums[2k] + bsums[2k+1]
			"vpmulld\t%%zmm8,\t%%zmm15,\t%%zmm11\n\t"
			"vpmulld\t%%zmm9,\t%%zmm15,\t%%zmm12\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm11,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm12,\t%%zmm12\n\t"
			"vfnmadd231ps\t%%zmm3,\t%%zmm11,\t%%zmm13\n\t"                      // res -= dmin * y->d * that
			"vfnmadd231ps\t%%zmm10,\t%%zmm12,\t%%zmm14\n\t"
			"vmovaps\t%%zmm13,\t0(%[RES])\n\t"
			"vmovaps\t%%zmm14,\t64(%[RES])\n\t"
			"add\t%[BY],\t%%r11\n\t"
			"vbroadcastss\t(%%r11),\t%%zmm0\n\t"                                // column 1: res[2] (x0.y1) and res[3] (x1.y1)
			"vmulps\t%%zmm0,\t%%zmm4,\t%%zmm1\n\t"
			"vmulps\t%%zmm0,\t%%zmm5,\t%%zmm2\n\t"
			"vmulps\t%%zmm0,\t%%zmm6,\t%%zmm3\n\t"
			"vmulps\t%%zmm0,\t%%zmm7,\t%%zmm10\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm17,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm25,\t%%zmm12\n\t"
			"vmovaps\t128(%[RES]),\t%%zmm13\n\t"
			"vmovaps\t192(%[RES]),\t%%zmm14\n\t"
			"vfmadd231ps\t%%zmm1,\t%%zmm11,\t%%zmm13\n\t"
			"vfmadd231ps\t%%zmm2,\t%%zmm12,\t%%zmm14\n\t"
			"vloadunpackld\t260(%%r11)%{sint16%},\t%%zmm15\n\t"
			"vloadunpackhd\t324(%%r11)%{sint16%},\t%%zmm15\n\t"
			"vpaddd\t%%zmm15%{cdab%},\t%%zmm15,\t%%zmm15\n\t"
			"vpmulld\t%%zmm8,\t%%zmm15,\t%%zmm11\n\t"
			"vpmulld\t%%zmm9,\t%%zmm15,\t%%zmm12\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm11,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm12,\t%%zmm12\n\t"
			"vfnmadd231ps\t%%zmm3,\t%%zmm11,\t%%zmm13\n\t"
			"vfnmadd231ps\t%%zmm10,\t%%zmm12,\t%%zmm14\n\t"
			"vmovaps\t%%zmm13,\t128(%[RES])\n\t"
			"vmovaps\t%%zmm14,\t192(%[RES])\n\t"
			"add\t%[BY],\t%%r11\n\t"
			"vbroadcastss\t(%%r11),\t%%zmm0\n\t"                                // column 2: res[4] (x0.y2) and res[5] (x1.y2)
			"vmulps\t%%zmm0,\t%%zmm4,\t%%zmm1\n\t"
			"vmulps\t%%zmm0,\t%%zmm5,\t%%zmm2\n\t"
			"vmulps\t%%zmm0,\t%%zmm6,\t%%zmm3\n\t"
			"vmulps\t%%zmm0,\t%%zmm7,\t%%zmm10\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm18,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm26,\t%%zmm12\n\t"
			"vmovaps\t256(%[RES]),\t%%zmm13\n\t"
			"vmovaps\t320(%[RES]),\t%%zmm14\n\t"
			"vfmadd231ps\t%%zmm1,\t%%zmm11,\t%%zmm13\n\t"
			"vfmadd231ps\t%%zmm2,\t%%zmm12,\t%%zmm14\n\t"
			"vloadunpackld\t260(%%r11)%{sint16%},\t%%zmm15\n\t"
			"vloadunpackhd\t324(%%r11)%{sint16%},\t%%zmm15\n\t"
			"vpaddd\t%%zmm15%{cdab%},\t%%zmm15,\t%%zmm15\n\t"
			"vpmulld\t%%zmm8,\t%%zmm15,\t%%zmm11\n\t"
			"vpmulld\t%%zmm9,\t%%zmm15,\t%%zmm12\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm11,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm12,\t%%zmm12\n\t"
			"vfnmadd231ps\t%%zmm3,\t%%zmm11,\t%%zmm13\n\t"
			"vfnmadd231ps\t%%zmm10,\t%%zmm12,\t%%zmm14\n\t"
			"vmovaps\t%%zmm13,\t256(%[RES])\n\t"
			"vmovaps\t%%zmm14,\t320(%[RES])\n\t"
			"add\t%[BY],\t%%r11\n\t"
			"vbroadcastss\t(%%r11),\t%%zmm0\n\t"                                // column 3: res[6] (x0.y3) and res[7] (x1.y3)
			"vmulps\t%%zmm0,\t%%zmm4,\t%%zmm1\n\t"
			"vmulps\t%%zmm0,\t%%zmm5,\t%%zmm2\n\t"
			"vmulps\t%%zmm0,\t%%zmm6,\t%%zmm3\n\t"
			"vmulps\t%%zmm0,\t%%zmm7,\t%%zmm10\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm19,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm27,\t%%zmm12\n\t"
			"vmovaps\t384(%[RES]),\t%%zmm13\n\t"
			"vmovaps\t448(%[RES]),\t%%zmm14\n\t"
			"vfmadd231ps\t%%zmm1,\t%%zmm11,\t%%zmm13\n\t"
			"vfmadd231ps\t%%zmm2,\t%%zmm12,\t%%zmm14\n\t"
			"vloadunpackld\t260(%%r11)%{sint16%},\t%%zmm15\n\t"
			"vloadunpackhd\t324(%%r11)%{sint16%},\t%%zmm15\n\t"
			"vpaddd\t%%zmm15%{cdab%},\t%%zmm15,\t%%zmm15\n\t"
			"vpmulld\t%%zmm8,\t%%zmm15,\t%%zmm11\n\t"
			"vpmulld\t%%zmm9,\t%%zmm15,\t%%zmm12\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm11,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm12,\t%%zmm12\n\t"
			"vfnmadd231ps\t%%zmm3,\t%%zmm11,\t%%zmm13\n\t"
			"vfnmadd231ps\t%%zmm10,\t%%zmm12,\t%%zmm14\n\t"
			"vmovaps\t%%zmm13,\t384(%[RES])\n\t"
			"vmovaps\t%%zmm14,\t448(%[RES])\n\t"
			"add\t%[BY],\t%%r11\n\t"
			"vbroadcastss\t(%%r11),\t%%zmm0\n\t"                                // column 4: res[8] (x0.y4) and res[9] (x1.y4)
			"vmulps\t%%zmm0,\t%%zmm4,\t%%zmm1\n\t"
			"vmulps\t%%zmm0,\t%%zmm5,\t%%zmm2\n\t"
			"vmulps\t%%zmm0,\t%%zmm6,\t%%zmm3\n\t"
			"vmulps\t%%zmm0,\t%%zmm7,\t%%zmm10\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm20,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm28,\t%%zmm12\n\t"
			"vmovaps\t512(%[RES]),\t%%zmm13\n\t"
			"vmovaps\t576(%[RES]),\t%%zmm14\n\t"
			"vfmadd231ps\t%%zmm1,\t%%zmm11,\t%%zmm13\n\t"
			"vfmadd231ps\t%%zmm2,\t%%zmm12,\t%%zmm14\n\t"
			"vloadunpackld\t260(%%r11)%{sint16%},\t%%zmm15\n\t"
			"vloadunpackhd\t324(%%r11)%{sint16%},\t%%zmm15\n\t"
			"vpaddd\t%%zmm15%{cdab%},\t%%zmm15,\t%%zmm15\n\t"
			"vpmulld\t%%zmm8,\t%%zmm15,\t%%zmm11\n\t"
			"vpmulld\t%%zmm9,\t%%zmm15,\t%%zmm12\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm11,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm12,\t%%zmm12\n\t"
			"vfnmadd231ps\t%%zmm3,\t%%zmm11,\t%%zmm13\n\t"
			"vfnmadd231ps\t%%zmm10,\t%%zmm12,\t%%zmm14\n\t"
			"vmovaps\t%%zmm13,\t512(%[RES])\n\t"
			"vmovaps\t%%zmm14,\t576(%[RES])\n\t"
			"add\t%[BY],\t%%r11\n\t"
			"vbroadcastss\t(%%r11),\t%%zmm0\n\t"                                // column 5: res[10] (x0.y5) and res[11] (x1.y5)
			"vmulps\t%%zmm0,\t%%zmm4,\t%%zmm1\n\t"
			"vmulps\t%%zmm0,\t%%zmm5,\t%%zmm2\n\t"
			"vmulps\t%%zmm0,\t%%zmm6,\t%%zmm3\n\t"
			"vmulps\t%%zmm0,\t%%zmm7,\t%%zmm10\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm21,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm29,\t%%zmm12\n\t"
			"vmovaps\t640(%[RES]),\t%%zmm13\n\t"
			"vmovaps\t704(%[RES]),\t%%zmm14\n\t"
			"vfmadd231ps\t%%zmm1,\t%%zmm11,\t%%zmm13\n\t"
			"vfmadd231ps\t%%zmm2,\t%%zmm12,\t%%zmm14\n\t"
			"vloadunpackld\t260(%%r11)%{sint16%},\t%%zmm15\n\t"
			"vloadunpackhd\t324(%%r11)%{sint16%},\t%%zmm15\n\t"
			"vpaddd\t%%zmm15%{cdab%},\t%%zmm15,\t%%zmm15\n\t"
			"vpmulld\t%%zmm8,\t%%zmm15,\t%%zmm11\n\t"
			"vpmulld\t%%zmm9,\t%%zmm15,\t%%zmm12\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm11,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm12,\t%%zmm12\n\t"
			"vfnmadd231ps\t%%zmm3,\t%%zmm11,\t%%zmm13\n\t"
			"vfnmadd231ps\t%%zmm10,\t%%zmm12,\t%%zmm14\n\t"
			"vmovaps\t%%zmm13,\t640(%[RES])\n\t"
			"vmovaps\t%%zmm14,\t704(%[RES])\n\t"
			"add\t%[BY],\t%%r11\n\t"
			"vbroadcastss\t(%%r11),\t%%zmm0\n\t"                                // column 6: res[12] (x0.y6) and res[13] (x1.y6)
			"vmulps\t%%zmm0,\t%%zmm4,\t%%zmm1\n\t"
			"vmulps\t%%zmm0,\t%%zmm5,\t%%zmm2\n\t"
			"vmulps\t%%zmm0,\t%%zmm6,\t%%zmm3\n\t"
			"vmulps\t%%zmm0,\t%%zmm7,\t%%zmm10\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm22,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm30,\t%%zmm12\n\t"
			"vmovaps\t768(%[RES]),\t%%zmm13\n\t"
			"vmovaps\t832(%[RES]),\t%%zmm14\n\t"
			"vfmadd231ps\t%%zmm1,\t%%zmm11,\t%%zmm13\n\t"
			"vfmadd231ps\t%%zmm2,\t%%zmm12,\t%%zmm14\n\t"
			"vloadunpackld\t260(%%r11)%{sint16%},\t%%zmm15\n\t"
			"vloadunpackhd\t324(%%r11)%{sint16%},\t%%zmm15\n\t"
			"vpaddd\t%%zmm15%{cdab%},\t%%zmm15,\t%%zmm15\n\t"
			"vpmulld\t%%zmm8,\t%%zmm15,\t%%zmm11\n\t"
			"vpmulld\t%%zmm9,\t%%zmm15,\t%%zmm12\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm11,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm12,\t%%zmm12\n\t"
			"vfnmadd231ps\t%%zmm3,\t%%zmm11,\t%%zmm13\n\t"
			"vfnmadd231ps\t%%zmm10,\t%%zmm12,\t%%zmm14\n\t"
			"vmovaps\t%%zmm13,\t768(%[RES])\n\t"
			"vmovaps\t%%zmm14,\t832(%[RES])\n\t"
			"add\t%[BY],\t%%r11\n\t"
			"vbroadcastss\t(%%r11),\t%%zmm0\n\t"                                // column 7: res[14] (x0.y7) and res[15] (x1.y7)
			"vmulps\t%%zmm0,\t%%zmm4,\t%%zmm1\n\t"
			"vmulps\t%%zmm0,\t%%zmm5,\t%%zmm2\n\t"
			"vmulps\t%%zmm0,\t%%zmm6,\t%%zmm3\n\t"
			"vmulps\t%%zmm0,\t%%zmm7,\t%%zmm10\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm23,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm31,\t%%zmm12\n\t"
			"vmovaps\t896(%[RES]),\t%%zmm13\n\t"
			"vmovaps\t960(%[RES]),\t%%zmm14\n\t"
			"vfmadd231ps\t%%zmm1,\t%%zmm11,\t%%zmm13\n\t"
			"vfmadd231ps\t%%zmm2,\t%%zmm12,\t%%zmm14\n\t"
			"vloadunpackld\t260(%%r11)%{sint16%},\t%%zmm15\n\t"
			"vloadunpackhd\t324(%%r11)%{sint16%},\t%%zmm15\n\t"
			"vpaddd\t%%zmm15%{cdab%},\t%%zmm15,\t%%zmm15\n\t"
			"vpmulld\t%%zmm8,\t%%zmm15,\t%%zmm11\n\t"
			"vpmulld\t%%zmm9,\t%%zmm15,\t%%zmm12\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm11,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm12,\t%%zmm12\n\t"
			"vfnmadd231ps\t%%zmm3,\t%%zmm11,\t%%zmm13\n\t"
			"vfnmadd231ps\t%%zmm10,\t%%zmm12,\t%%zmm14\n\t"
			"vmovaps\t%%zmm13,\t896(%[RES])\n\t"
			"vmovaps\t%%zmm14,\t960(%[RES])\n\t"
			:
			: [X0]    "r" (x0),
			  [X1]    "r" (x1),
			  [Y0]    "r" (y0),
			  [BY]    "r" (by),
			  [YQ]    "r" (yq),
			  [RES]   "r" (res),
			  [MASK]  "m" (mask4),
			  [MASK6] "m" (mask6),
			  [LOW]   "m" (low32),
			  [BIT5]  "m" (bit532),
			  [BITS]  "m" (bits),
			  [IDXA]  "m" (idxA),
			  [IDXB]  "m" (idxB)
			: "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7",
			  "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15",
			  "zmm16", "zmm17", "zmm18", "zmm19", "zmm20", "zmm21", "zmm22", "zmm23",
			  "zmm24", "zmm25", "zmm26", "zmm27", "zmm28", "zmm29", "zmm30", "zmm31",
			  "k1", "k2", "k3", "k4", "cc", "ecx", "r8", "r9", "r10", "r11", "r12", "r13", "memory");
}
 
void ggml_vec_dot_q5_K_q8_K_2x8a(int n, float * restrict s, size_t bs, const void * restrict vx, size_t bx, const void * restrict vy, size_t by, const void * restrict yq);
void ggml_vec_dot_q5_K_q8_K_2x8a(int n, float * restrict s, size_t bs, const void * restrict vx, size_t bx, const void * restrict vy, size_t by, const void * restrict yq)
{
  const block_q5_K * restrict x0 = vx;
  const block_q5_K * restrict x1 = (const block_q5_K *) ((const uint8_t *) vx + bx);
  const block_q8_K * restrict y0 = vy;

  const int nb = n / QK_K;

  struct {
    float32x16_t sums[16];
    int32_t      scratch[32];
  } acc __attribute__((aligned(64)));

  for (int k = 0; k < 16; ++k) GGML_F32x16_VEC_ZERO(&acc.sums[k]);

  for (int i = 0; i < nb; ++i) {
    GGML_Q5K_Q8K_BLOCK_FMA_2x8A_U(&x0[i], &x1[i], &y0[i], by, (const uint8_t *) yq + (size_t) i * 2048, acc.sums);
  }

  for (int c = 0; c < 8; ++c) {
    for (int r = 0; r < 2; ++r) {
      float sum = 0.0f;
      for (int l = 0; l < GGML_F32_EPR; ++l) sum += ((float *) &acc.sums[2*c + r])[l];
      s[c*bs + r] = sum;
    }
  }
}

// 2x8a for np pairs of rows (np <= 8) with the same 8 columns, the blocks in the outer loop: the 8 bit values
// of one block of the 8 columns (2 KB of yq) are used for up to 4 pairs while they are in L1, instead of all
// of yq (2 KB per block, 28 KB for 3584 values) being read again for every pair. Pair p: rows vx + p*bxp and
// vx + p*bxp + bx, results at s + p*sp + c*bs + r. The same block order and sums per pair as 2x8a, so the
// results are bit-identical to it.
void ggml_vec_dot_q5_K_q8_K_2x8a_rows(int n, int np, float * restrict s, size_t bs, size_t sp, const void * restrict vx, size_t bx, size_t bxp, const void * restrict vy, size_t by, const void * restrict yq);
void ggml_vec_dot_q5_K_q8_K_2x8a_rows(int n, int np, float * restrict s, size_t bs, size_t sp, const void * restrict vx, size_t bx, size_t bxp, const void * restrict vy, size_t by, const void * restrict yq)
{
  const int nb = n / QK_K;

  struct knc_acc8 {
    float32x16_t sums[16];
    int32_t      scratch[32];   // the block kernel uses the 128 bytes after sums[15]
  };
  struct knc_acc8 acc[4] __attribute__((aligned(64)));

  for (int p0 = 0; p0 < np; p0 += 4) {
    const int pn = np - p0 < 4 ? np - p0 : 4;
    for (int p = 0; p < pn; ++p) {
      for (int k = 0; k < 16; ++k) GGML_F32x16_VEC_ZERO(&acc[p].sums[k]);
    }
    for (int i = 0; i < nb; ++i) {
      const block_q8_K * y0  = (const block_q8_K *) vy + i;
      const uint8_t *    yqi = (const uint8_t *) yq + (size_t) i * 2048;
      for (int p = 0; p < pn; ++p) {
        const uint8_t *    xp = (const uint8_t *) vx + (size_t) (p0 + p) * bxp;
        const block_q5_K * x0 = (const block_q5_K *) xp + i;
        const block_q5_K * x1 = (const block_q5_K *) (xp + bx) + i;
        GGML_Q5K_Q8K_BLOCK_FMA_2x8A_U(x0, x1, y0, by, yqi, acc[p].sums);
      }
    }
    for (int p = 0; p < pn; ++p) {
      for (int c = 0; c < 8; ++c) {
        for (int r = 0; r < 2; ++r) {
          float sum = 0.0f;
          for (int l = 0; l < GGML_F32_EPR; ++l) sum += ((float *) &acc[p].sums[2*c + r])[l];
          s[(size_t) (p0 + p) * sp + c*bs + r] = sum;
        }
      }
    }
  }
}

// The 2x8a block kernel (unrolled) for vH weights (ggml_knc_repack_q5_K_vh): the same arithmetic in the same
// order as GGML_Q5K_Q8K_BLOCK_FMA_2x8A_U, so bit-identical to it on the same weights; only the unpacking of the
// 5 bit values differs. The words A and B of both rows stay in zmm4-7 for all 4 passes, where qh was.
void GGML_Q5K_Q8K_BLOCK_FMA_2x8A_VH (const block_q5_K * x0, const block_q5_K * x1, const block_q8_K * y0, size_t by, const uint8_t * yq, float32x16_t * res);
__attribute__((noinline))
void GGML_Q5K_Q8K_BLOCK_FMA_2x8A_VH (const block_q5_K * x0, const block_q5_K * x1, const block_q8_K * y0, size_t by, const uint8_t * yq, float32x16_t * res)
{
  static const uint8_t mask4 = 0x0F;
  static const uint8_t mask6 = 0x3F;
  static const int32_t low32  = 0x0F;
  static const int32_t bit532 = 0x10;
  static const int32_t m532   = 0x1F;
  static const int32_t bits[8] __attribute__((aligned(64))) = { 1, 2, 4, 8, 16, 32, 64, 128 };
  static const int32_t idxA[16] __attribute__((aligned(64))) = { 0, 1, 2, 3,  8, 9, 10, 11,  4, 5, 6, 7,  8, 9, 10, 11 };
  static const int32_t idxB[16] __attribute__((aligned(64))) = { 0, 0, 0, 0,  0, 1, 2, 3,    0, 0, 0, 0,  4, 5, 6, 7 };

  __asm__ __volatile__ (
			"vprefetch0\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L1) "(%[X0])\n\t"
			"vprefetch0\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L1) "+64(%[X0])\n\t"
			"vprefetch0\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L1) "+128(%[X0])\n\t"
			"vprefetch0\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L1) "(%[X1])\n\t"
			"vprefetch0\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L1) "+64(%[X1])\n\t"
			"vprefetch0\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L1) "+128(%[X1])\n\t"
			"vprefetch1\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L2) "(%[X0])\n\t"
			"vprefetch1\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L2) "+64(%[X0])\n\t"
			"vprefetch1\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L2) "+128(%[X0])\n\t"
			"vprefetch1\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L2) "(%[X1])\n\t"
			"vprefetch1\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L2) "+64(%[X1])\n\t"
			"vprefetch1\t" GGML_PHI_Q5K_STR(GGML_PHI_Q5K_PF_L2) "+128(%[X1])\n\t"
			"mov\t%[YQ],\t%%r10\n\t"                                            // r10: the 8 bit values of y0-y7, packed and aligned
			"lea\t1024(%[RES]),\t%%r12\n\t"                                     // r12: the unpacked scales and mins (scratch after res[15])
			"lea\t%[BITS],\t%%r13\n\t"                                          // r13: the qh bit of this half pass
			"vloadunpackld\t4(%[X0])%{uint8%},\t%%zmm0\n\t"                     // x0->scales, one byte per lane
			"vloadunpackhd\t68(%[X0])%{uint8%},\t%%zmm0\n\t"
			"vloadunpackld\t4(%[X1])%{uint8%},\t%%zmm1\n\t"                     // x1->scales
			"vloadunpackhd\t68(%[X1])%{uint8%},\t%%zmm1\n\t"
			"vmovdqa32\t%[IDXA],\t%%zmm2\n\t"                                   // where the low bits of each output byte come from
			"vmovdqa32\t%[IDXB],\t%%zmm3\n\t"                                   // and where its top two bits come from
			"vpermd\t%%zmm0,\t%%zmm2,\t%%zmm8\n\t"
			"vpermd\t%%zmm0,\t%%zmm3,\t%%zmm9\n\t"
			"vpermd\t%%zmm1,\t%%zmm2,\t%%zmm10\n\t"
			"vpermd\t%%zmm1,\t%%zmm3,\t%%zmm11\n\t"
			"mov\t$0xF000,\t%%ecx\n\t"                                          // lanes 12-15: mins 4-7
			"kmov\t%%ecx,\t%%k3\n\t"
			"mov\t$0xF0F0,\t%%ecx\n\t"                                          // lanes 4-7 and 12-15: built from two parts
			"kmov\t%%ecx,\t%%k4\n\t"
			"vpbroadcastd\t%[MASK]%{uint8%},\t%%zmm12\n\t"                      // 0x0F
			"vpbroadcastd\t%[MASK6]%{uint8%},\t%%zmm13\n\t"                     // 0x3F
			"vpsrld\t$4,\t%%zmm8,\t%%zmm8%{%%k3%}\n\t"
			"vpsrld\t$4,\t%%zmm10,\t%%zmm10%{%%k3%}\n\t"
			"vpsrld\t$6,\t%%zmm9,\t%%zmm9\n\t"
			"vpsrld\t$6,\t%%zmm11,\t%%zmm11\n\t"
			"vpslld\t$4,\t%%zmm9,\t%%zmm9\n\t"
			"vpslld\t$4,\t%%zmm11,\t%%zmm11\n\t"
			"vpandd\t%%zmm13,\t%%zmm8,\t%%zmm14\n\t"
			"vpandd\t%%zmm13,\t%%zmm10,\t%%zmm15\n\t"
			"vpandd\t%%zmm12,\t%%zmm8,\t%%zmm14%{%%k4%}\n\t"
			"vpandd\t%%zmm12,\t%%zmm10,\t%%zmm15%{%%k4%}\n\t"
			"vpord\t%%zmm9,\t%%zmm14,\t%%zmm14%{%%k4%}\n\t"
			"vpord\t%%zmm11,\t%%zmm15,\t%%zmm15%{%%k4%}\n\t"
			"vmovdqa32\t%%zmm14%{uint8%},\t(%%r12)\n\t"                         // x0: scales in bytes 0-7, mins in 8-15
			"vmovdqa32\t%%zmm15%{uint8%},\t16(%%r12)\n\t"                       // x1: the same
			"vpxord\t%%zmm16,\t%%zmm16,\t%%zmm16\n\t"                              // the 16 sums: x0.y_c in zmm16+c, x1.y_c in zmm24+c
			"vpxord\t%%zmm17,\t%%zmm17,\t%%zmm17\n\t"
			"vpxord\t%%zmm18,\t%%zmm18,\t%%zmm18\n\t"
			"vpxord\t%%zmm19,\t%%zmm19,\t%%zmm19\n\t"
			"vpxord\t%%zmm20,\t%%zmm20,\t%%zmm20\n\t"
			"vpxord\t%%zmm21,\t%%zmm21,\t%%zmm21\n\t"
			"vpxord\t%%zmm22,\t%%zmm22,\t%%zmm22\n\t"
			"vpxord\t%%zmm23,\t%%zmm23,\t%%zmm23\n\t"
			"vpxord\t%%zmm24,\t%%zmm24,\t%%zmm24\n\t"
			"vpxord\t%%zmm25,\t%%zmm25,\t%%zmm25\n\t"
			"vpxord\t%%zmm26,\t%%zmm26,\t%%zmm26\n\t"
			"vpxord\t%%zmm27,\t%%zmm27,\t%%zmm27\n\t"
			"vpxord\t%%zmm28,\t%%zmm28,\t%%zmm28\n\t"
			"vpxord\t%%zmm29,\t%%zmm29,\t%%zmm29\n\t"
			"vpxord\t%%zmm30,\t%%zmm30,\t%%zmm30\n\t"
			"vpxord\t%%zmm31,\t%%zmm31,\t%%zmm31\n\t"
			"vloadunpackld\t16(%[X0]),\t%%zmm4\n\t"                               // vH word A of x0: groups 0-5; bits 0-1: the 5th bits of groups 12, 13
			"vloadunpackhd\t80(%[X0]),\t%%zmm4\n\t"
			"vloadunpackld\t16(%[X1]),\t%%zmm5\n\t"                               // and of x1
			"vloadunpackhd\t80(%[X1]),\t%%zmm5\n\t"
			"vpsrld\t$2,\t%%zmm4,\t%%zmm8\n\t"
			"vpandd\t%[M5]%{1to16%},\t%%zmm8,\t%%zmm8\n\t"
			"vpsrld\t$7,\t%%zmm4,\t%%zmm9\n\t"
			"vpandd\t%[M5]%{1to16%},\t%%zmm9,\t%%zmm9\n\t"
			"vpsrld\t$12,\t%%zmm4,\t%%zmm10\n\t"
			"vpandd\t%[M5]%{1to16%},\t%%zmm10,\t%%zmm10\n\t"
			"vpsrld\t$17,\t%%zmm4,\t%%zmm11\n\t"
			"vpandd\t%[M5]%{1to16%},\t%%zmm11,\t%%zmm11\n\t"
			"vpsrld\t$2,\t%%zmm5,\t%%zmm12\n\t"
			"vpandd\t%[M5]%{1to16%},\t%%zmm12,\t%%zmm12\n\t"
			"vpsrld\t$7,\t%%zmm5,\t%%zmm13\n\t"
			"vpandd\t%[M5]%{1to16%},\t%%zmm13,\t%%zmm13\n\t"
			"vpsrld\t$12,\t%%zmm5,\t%%zmm14\n\t"
			"vpandd\t%[M5]%{1to16%},\t%%zmm14,\t%%zmm14\n\t"
			"vpsrld\t$17,\t%%zmm5,\t%%zmm15\n\t"
			"vpandd\t%[M5]%{1to16%},\t%%zmm15,\t%%zmm15\n\t"
			"vpbroadcastd\t0(%%r12)%{uint8%},\t%%zmm0\n\t"                       // x0: scale of values 0-31
			"vpbroadcastd\t1(%%r12)%{uint8%},\t%%zmm1\n\t"                      // x0: scale of values 32-63
			"vpbroadcastd\t16(%%r12)%{uint8%},\t%%zmm2\n\t"                     // x1: the same
			"vpbroadcastd\t17(%%r12)%{uint8%},\t%%zmm3\n\t"
			"vpmulld\t%%zmm0,\t%%zmm8,\t%%zmm8\n\t"                             // scale once, for all eight columns
			"vpmulld\t%%zmm0,\t%%zmm9,\t%%zmm9\n\t"
			"vpmulld\t%%zmm1,\t%%zmm10,\t%%zmm10\n\t"
			"vpmulld\t%%zmm1,\t%%zmm11,\t%%zmm11\n\t"
			"vpmulld\t%%zmm2,\t%%zmm12,\t%%zmm12\n\t"
			"vpmulld\t%%zmm2,\t%%zmm13,\t%%zmm13\n\t"
			"vpmulld\t%%zmm3,\t%%zmm14,\t%%zmm14\n\t"
			"vpmulld\t%%zmm3,\t%%zmm15,\t%%zmm15\n\t"
			"vpmadd231d\t0(%%r10)%{sint8%},\t%%zmm8,\t%%zmm16\n\t"              // 64 multiply-adds, y straight from the packed copy: column c at c*256 + k*16
			"vpmadd231d\t0(%%r10)%{sint8%},\t%%zmm12,\t%%zmm24\n\t"
			"vpmadd231d\t256(%%r10)%{sint8%},\t%%zmm8,\t%%zmm17\n\t"
			"vpmadd231d\t256(%%r10)%{sint8%},\t%%zmm12,\t%%zmm25\n\t"
			"vpmadd231d\t512(%%r10)%{sint8%},\t%%zmm8,\t%%zmm18\n\t"
			"vpmadd231d\t512(%%r10)%{sint8%},\t%%zmm12,\t%%zmm26\n\t"
			"vpmadd231d\t768(%%r10)%{sint8%},\t%%zmm8,\t%%zmm19\n\t"
			"vpmadd231d\t768(%%r10)%{sint8%},\t%%zmm12,\t%%zmm27\n\t"
			"vpmadd231d\t1024(%%r10)%{sint8%},\t%%zmm8,\t%%zmm20\n\t"
			"vpmadd231d\t1024(%%r10)%{sint8%},\t%%zmm12,\t%%zmm28\n\t"
			"vpmadd231d\t1280(%%r10)%{sint8%},\t%%zmm8,\t%%zmm21\n\t"
			"vpmadd231d\t1280(%%r10)%{sint8%},\t%%zmm12,\t%%zmm29\n\t"
			"vpmadd231d\t1536(%%r10)%{sint8%},\t%%zmm8,\t%%zmm22\n\t"
			"vpmadd231d\t1536(%%r10)%{sint8%},\t%%zmm12,\t%%zmm30\n\t"
			"vpmadd231d\t1792(%%r10)%{sint8%},\t%%zmm8,\t%%zmm23\n\t"
			"vpmadd231d\t1792(%%r10)%{sint8%},\t%%zmm12,\t%%zmm31\n\t"
			"vpmadd231d\t16(%%r10)%{sint8%},\t%%zmm9,\t%%zmm16\n\t"
			"vpmadd231d\t16(%%r10)%{sint8%},\t%%zmm13,\t%%zmm24\n\t"
			"vpmadd231d\t272(%%r10)%{sint8%},\t%%zmm9,\t%%zmm17\n\t"
			"vpmadd231d\t272(%%r10)%{sint8%},\t%%zmm13,\t%%zmm25\n\t"
			"vpmadd231d\t528(%%r10)%{sint8%},\t%%zmm9,\t%%zmm18\n\t"
			"vpmadd231d\t528(%%r10)%{sint8%},\t%%zmm13,\t%%zmm26\n\t"
			"vpmadd231d\t784(%%r10)%{sint8%},\t%%zmm9,\t%%zmm19\n\t"
			"vpmadd231d\t784(%%r10)%{sint8%},\t%%zmm13,\t%%zmm27\n\t"
			"vpmadd231d\t1040(%%r10)%{sint8%},\t%%zmm9,\t%%zmm20\n\t"
			"vpmadd231d\t1040(%%r10)%{sint8%},\t%%zmm13,\t%%zmm28\n\t"
			"vpmadd231d\t1296(%%r10)%{sint8%},\t%%zmm9,\t%%zmm21\n\t"
			"vpmadd231d\t1296(%%r10)%{sint8%},\t%%zmm13,\t%%zmm29\n\t"
			"vpmadd231d\t1552(%%r10)%{sint8%},\t%%zmm9,\t%%zmm22\n\t"
			"vpmadd231d\t1552(%%r10)%{sint8%},\t%%zmm13,\t%%zmm30\n\t"
			"vpmadd231d\t1808(%%r10)%{sint8%},\t%%zmm9,\t%%zmm23\n\t"
			"vpmadd231d\t1808(%%r10)%{sint8%},\t%%zmm13,\t%%zmm31\n\t"
			"vpmadd231d\t32(%%r10)%{sint8%},\t%%zmm10,\t%%zmm16\n\t"
			"vpmadd231d\t32(%%r10)%{sint8%},\t%%zmm14,\t%%zmm24\n\t"
			"vpmadd231d\t288(%%r10)%{sint8%},\t%%zmm10,\t%%zmm17\n\t"
			"vpmadd231d\t288(%%r10)%{sint8%},\t%%zmm14,\t%%zmm25\n\t"
			"vpmadd231d\t544(%%r10)%{sint8%},\t%%zmm10,\t%%zmm18\n\t"
			"vpmadd231d\t544(%%r10)%{sint8%},\t%%zmm14,\t%%zmm26\n\t"
			"vpmadd231d\t800(%%r10)%{sint8%},\t%%zmm10,\t%%zmm19\n\t"
			"vpmadd231d\t800(%%r10)%{sint8%},\t%%zmm14,\t%%zmm27\n\t"
			"vpmadd231d\t1056(%%r10)%{sint8%},\t%%zmm10,\t%%zmm20\n\t"
			"vpmadd231d\t1056(%%r10)%{sint8%},\t%%zmm14,\t%%zmm28\n\t"
			"vpmadd231d\t1312(%%r10)%{sint8%},\t%%zmm10,\t%%zmm21\n\t"
			"vpmadd231d\t1312(%%r10)%{sint8%},\t%%zmm14,\t%%zmm29\n\t"
			"vpmadd231d\t1568(%%r10)%{sint8%},\t%%zmm10,\t%%zmm22\n\t"
			"vpmadd231d\t1568(%%r10)%{sint8%},\t%%zmm14,\t%%zmm30\n\t"
			"vpmadd231d\t1824(%%r10)%{sint8%},\t%%zmm10,\t%%zmm23\n\t"
			"vpmadd231d\t1824(%%r10)%{sint8%},\t%%zmm14,\t%%zmm31\n\t"
			"vpmadd231d\t48(%%r10)%{sint8%},\t%%zmm11,\t%%zmm16\n\t"
			"vpmadd231d\t48(%%r10)%{sint8%},\t%%zmm15,\t%%zmm24\n\t"
			"vpmadd231d\t304(%%r10)%{sint8%},\t%%zmm11,\t%%zmm17\n\t"
			"vpmadd231d\t304(%%r10)%{sint8%},\t%%zmm15,\t%%zmm25\n\t"
			"vpmadd231d\t560(%%r10)%{sint8%},\t%%zmm11,\t%%zmm18\n\t"
			"vpmadd231d\t560(%%r10)%{sint8%},\t%%zmm15,\t%%zmm26\n\t"
			"vpmadd231d\t816(%%r10)%{sint8%},\t%%zmm11,\t%%zmm19\n\t"
			"vpmadd231d\t816(%%r10)%{sint8%},\t%%zmm15,\t%%zmm27\n\t"
			"vpmadd231d\t1072(%%r10)%{sint8%},\t%%zmm11,\t%%zmm20\n\t"
			"vpmadd231d\t1072(%%r10)%{sint8%},\t%%zmm15,\t%%zmm28\n\t"
			"vpmadd231d\t1328(%%r10)%{sint8%},\t%%zmm11,\t%%zmm21\n\t"
			"vpmadd231d\t1328(%%r10)%{sint8%},\t%%zmm15,\t%%zmm29\n\t"
			"vpmadd231d\t1584(%%r10)%{sint8%},\t%%zmm11,\t%%zmm22\n\t"
			"vpmadd231d\t1584(%%r10)%{sint8%},\t%%zmm15,\t%%zmm30\n\t"
			"vpmadd231d\t1840(%%r10)%{sint8%},\t%%zmm11,\t%%zmm23\n\t"
			"vpmadd231d\t1840(%%r10)%{sint8%},\t%%zmm15,\t%%zmm31\n\t"
			"vloadunpackld\t80(%[X0]),\t%%zmm6\n\t"                               // vH word B of x0: groups 6-11; bits 0-1: the 5th bits of groups 14, 15
			"vloadunpackhd\t144(%[X0]),\t%%zmm6\n\t"
			"vloadunpackld\t80(%[X1]),\t%%zmm7\n\t"                               // and of x1
			"vloadunpackhd\t144(%[X1]),\t%%zmm7\n\t"
			"vpsrld\t$22,\t%%zmm4,\t%%zmm8\n\t"
			"vpandd\t%[M5]%{1to16%},\t%%zmm8,\t%%zmm8\n\t"
			"vpsrld\t$27,\t%%zmm4,\t%%zmm9\n\t"
			"vpsrld\t$2,\t%%zmm6,\t%%zmm10\n\t"
			"vpandd\t%[M5]%{1to16%},\t%%zmm10,\t%%zmm10\n\t"
			"vpsrld\t$7,\t%%zmm6,\t%%zmm11\n\t"
			"vpandd\t%[M5]%{1to16%},\t%%zmm11,\t%%zmm11\n\t"
			"vpsrld\t$22,\t%%zmm5,\t%%zmm12\n\t"
			"vpandd\t%[M5]%{1to16%},\t%%zmm12,\t%%zmm12\n\t"
			"vpsrld\t$27,\t%%zmm5,\t%%zmm13\n\t"
			"vpsrld\t$2,\t%%zmm7,\t%%zmm14\n\t"
			"vpandd\t%[M5]%{1to16%},\t%%zmm14,\t%%zmm14\n\t"
			"vpsrld\t$7,\t%%zmm7,\t%%zmm15\n\t"
			"vpandd\t%[M5]%{1to16%},\t%%zmm15,\t%%zmm15\n\t"
			"vpbroadcastd\t2(%%r12)%{uint8%},\t%%zmm0\n\t"                       // x0: scale of values 0-31
			"vpbroadcastd\t3(%%r12)%{uint8%},\t%%zmm1\n\t"                      // x0: scale of values 32-63
			"vpbroadcastd\t18(%%r12)%{uint8%},\t%%zmm2\n\t"                     // x1: the same
			"vpbroadcastd\t19(%%r12)%{uint8%},\t%%zmm3\n\t"
			"vpmulld\t%%zmm0,\t%%zmm8,\t%%zmm8\n\t"                             // scale once, for all eight columns
			"vpmulld\t%%zmm0,\t%%zmm9,\t%%zmm9\n\t"
			"vpmulld\t%%zmm1,\t%%zmm10,\t%%zmm10\n\t"
			"vpmulld\t%%zmm1,\t%%zmm11,\t%%zmm11\n\t"
			"vpmulld\t%%zmm2,\t%%zmm12,\t%%zmm12\n\t"
			"vpmulld\t%%zmm2,\t%%zmm13,\t%%zmm13\n\t"
			"vpmulld\t%%zmm3,\t%%zmm14,\t%%zmm14\n\t"
			"vpmulld\t%%zmm3,\t%%zmm15,\t%%zmm15\n\t"
			"vpmadd231d\t64(%%r10)%{sint8%},\t%%zmm8,\t%%zmm16\n\t"              // 64 multiply-adds, y straight from the packed copy: column c at c*256 + k*16
			"vpmadd231d\t64(%%r10)%{sint8%},\t%%zmm12,\t%%zmm24\n\t"
			"vpmadd231d\t320(%%r10)%{sint8%},\t%%zmm8,\t%%zmm17\n\t"
			"vpmadd231d\t320(%%r10)%{sint8%},\t%%zmm12,\t%%zmm25\n\t"
			"vpmadd231d\t576(%%r10)%{sint8%},\t%%zmm8,\t%%zmm18\n\t"
			"vpmadd231d\t576(%%r10)%{sint8%},\t%%zmm12,\t%%zmm26\n\t"
			"vpmadd231d\t832(%%r10)%{sint8%},\t%%zmm8,\t%%zmm19\n\t"
			"vpmadd231d\t832(%%r10)%{sint8%},\t%%zmm12,\t%%zmm27\n\t"
			"vpmadd231d\t1088(%%r10)%{sint8%},\t%%zmm8,\t%%zmm20\n\t"
			"vpmadd231d\t1088(%%r10)%{sint8%},\t%%zmm12,\t%%zmm28\n\t"
			"vpmadd231d\t1344(%%r10)%{sint8%},\t%%zmm8,\t%%zmm21\n\t"
			"vpmadd231d\t1344(%%r10)%{sint8%},\t%%zmm12,\t%%zmm29\n\t"
			"vpmadd231d\t1600(%%r10)%{sint8%},\t%%zmm8,\t%%zmm22\n\t"
			"vpmadd231d\t1600(%%r10)%{sint8%},\t%%zmm12,\t%%zmm30\n\t"
			"vpmadd231d\t1856(%%r10)%{sint8%},\t%%zmm8,\t%%zmm23\n\t"
			"vpmadd231d\t1856(%%r10)%{sint8%},\t%%zmm12,\t%%zmm31\n\t"
			"vpmadd231d\t80(%%r10)%{sint8%},\t%%zmm9,\t%%zmm16\n\t"
			"vpmadd231d\t80(%%r10)%{sint8%},\t%%zmm13,\t%%zmm24\n\t"
			"vpmadd231d\t336(%%r10)%{sint8%},\t%%zmm9,\t%%zmm17\n\t"
			"vpmadd231d\t336(%%r10)%{sint8%},\t%%zmm13,\t%%zmm25\n\t"
			"vpmadd231d\t592(%%r10)%{sint8%},\t%%zmm9,\t%%zmm18\n\t"
			"vpmadd231d\t592(%%r10)%{sint8%},\t%%zmm13,\t%%zmm26\n\t"
			"vpmadd231d\t848(%%r10)%{sint8%},\t%%zmm9,\t%%zmm19\n\t"
			"vpmadd231d\t848(%%r10)%{sint8%},\t%%zmm13,\t%%zmm27\n\t"
			"vpmadd231d\t1104(%%r10)%{sint8%},\t%%zmm9,\t%%zmm20\n\t"
			"vpmadd231d\t1104(%%r10)%{sint8%},\t%%zmm13,\t%%zmm28\n\t"
			"vpmadd231d\t1360(%%r10)%{sint8%},\t%%zmm9,\t%%zmm21\n\t"
			"vpmadd231d\t1360(%%r10)%{sint8%},\t%%zmm13,\t%%zmm29\n\t"
			"vpmadd231d\t1616(%%r10)%{sint8%},\t%%zmm9,\t%%zmm22\n\t"
			"vpmadd231d\t1616(%%r10)%{sint8%},\t%%zmm13,\t%%zmm30\n\t"
			"vpmadd231d\t1872(%%r10)%{sint8%},\t%%zmm9,\t%%zmm23\n\t"
			"vpmadd231d\t1872(%%r10)%{sint8%},\t%%zmm13,\t%%zmm31\n\t"
			"vpmadd231d\t96(%%r10)%{sint8%},\t%%zmm10,\t%%zmm16\n\t"
			"vpmadd231d\t96(%%r10)%{sint8%},\t%%zmm14,\t%%zmm24\n\t"
			"vpmadd231d\t352(%%r10)%{sint8%},\t%%zmm10,\t%%zmm17\n\t"
			"vpmadd231d\t352(%%r10)%{sint8%},\t%%zmm14,\t%%zmm25\n\t"
			"vpmadd231d\t608(%%r10)%{sint8%},\t%%zmm10,\t%%zmm18\n\t"
			"vpmadd231d\t608(%%r10)%{sint8%},\t%%zmm14,\t%%zmm26\n\t"
			"vpmadd231d\t864(%%r10)%{sint8%},\t%%zmm10,\t%%zmm19\n\t"
			"vpmadd231d\t864(%%r10)%{sint8%},\t%%zmm14,\t%%zmm27\n\t"
			"vpmadd231d\t1120(%%r10)%{sint8%},\t%%zmm10,\t%%zmm20\n\t"
			"vpmadd231d\t1120(%%r10)%{sint8%},\t%%zmm14,\t%%zmm28\n\t"
			"vpmadd231d\t1376(%%r10)%{sint8%},\t%%zmm10,\t%%zmm21\n\t"
			"vpmadd231d\t1376(%%r10)%{sint8%},\t%%zmm14,\t%%zmm29\n\t"
			"vpmadd231d\t1632(%%r10)%{sint8%},\t%%zmm10,\t%%zmm22\n\t"
			"vpmadd231d\t1632(%%r10)%{sint8%},\t%%zmm14,\t%%zmm30\n\t"
			"vpmadd231d\t1888(%%r10)%{sint8%},\t%%zmm10,\t%%zmm23\n\t"
			"vpmadd231d\t1888(%%r10)%{sint8%},\t%%zmm14,\t%%zmm31\n\t"
			"vpmadd231d\t112(%%r10)%{sint8%},\t%%zmm11,\t%%zmm16\n\t"
			"vpmadd231d\t112(%%r10)%{sint8%},\t%%zmm15,\t%%zmm24\n\t"
			"vpmadd231d\t368(%%r10)%{sint8%},\t%%zmm11,\t%%zmm17\n\t"
			"vpmadd231d\t368(%%r10)%{sint8%},\t%%zmm15,\t%%zmm25\n\t"
			"vpmadd231d\t624(%%r10)%{sint8%},\t%%zmm11,\t%%zmm18\n\t"
			"vpmadd231d\t624(%%r10)%{sint8%},\t%%zmm15,\t%%zmm26\n\t"
			"vpmadd231d\t880(%%r10)%{sint8%},\t%%zmm11,\t%%zmm19\n\t"
			"vpmadd231d\t880(%%r10)%{sint8%},\t%%zmm15,\t%%zmm27\n\t"
			"vpmadd231d\t1136(%%r10)%{sint8%},\t%%zmm11,\t%%zmm20\n\t"
			"vpmadd231d\t1136(%%r10)%{sint8%},\t%%zmm15,\t%%zmm28\n\t"
			"vpmadd231d\t1392(%%r10)%{sint8%},\t%%zmm11,\t%%zmm21\n\t"
			"vpmadd231d\t1392(%%r10)%{sint8%},\t%%zmm15,\t%%zmm29\n\t"
			"vpmadd231d\t1648(%%r10)%{sint8%},\t%%zmm11,\t%%zmm22\n\t"
			"vpmadd231d\t1648(%%r10)%{sint8%},\t%%zmm15,\t%%zmm30\n\t"
			"vpmadd231d\t1904(%%r10)%{sint8%},\t%%zmm11,\t%%zmm23\n\t"
			"vpmadd231d\t1904(%%r10)%{sint8%},\t%%zmm15,\t%%zmm31\n\t"
			"vpsrld\t$12,\t%%zmm6,\t%%zmm8\n\t"
			"vpandd\t%[M5]%{1to16%},\t%%zmm8,\t%%zmm8\n\t"
			"vpsrld\t$17,\t%%zmm6,\t%%zmm9\n\t"
			"vpandd\t%[M5]%{1to16%},\t%%zmm9,\t%%zmm9\n\t"
			"vpsrld\t$22,\t%%zmm6,\t%%zmm10\n\t"
			"vpandd\t%[M5]%{1to16%},\t%%zmm10,\t%%zmm10\n\t"
			"vpsrld\t$27,\t%%zmm6,\t%%zmm11\n\t"
			"vpsrld\t$12,\t%%zmm7,\t%%zmm12\n\t"
			"vpandd\t%[M5]%{1to16%},\t%%zmm12,\t%%zmm12\n\t"
			"vpsrld\t$17,\t%%zmm7,\t%%zmm13\n\t"
			"vpandd\t%[M5]%{1to16%},\t%%zmm13,\t%%zmm13\n\t"
			"vpsrld\t$22,\t%%zmm7,\t%%zmm14\n\t"
			"vpandd\t%[M5]%{1to16%},\t%%zmm14,\t%%zmm14\n\t"
			"vpsrld\t$27,\t%%zmm7,\t%%zmm15\n\t"
			"vpbroadcastd\t4(%%r12)%{uint8%},\t%%zmm0\n\t"                       // x0: scale of values 0-31
			"vpbroadcastd\t5(%%r12)%{uint8%},\t%%zmm1\n\t"                      // x0: scale of values 32-63
			"vpbroadcastd\t20(%%r12)%{uint8%},\t%%zmm2\n\t"                     // x1: the same
			"vpbroadcastd\t21(%%r12)%{uint8%},\t%%zmm3\n\t"
			"vpmulld\t%%zmm0,\t%%zmm8,\t%%zmm8\n\t"                             // scale once, for all eight columns
			"vpmulld\t%%zmm0,\t%%zmm9,\t%%zmm9\n\t"
			"vpmulld\t%%zmm1,\t%%zmm10,\t%%zmm10\n\t"
			"vpmulld\t%%zmm1,\t%%zmm11,\t%%zmm11\n\t"
			"vpmulld\t%%zmm2,\t%%zmm12,\t%%zmm12\n\t"
			"vpmulld\t%%zmm2,\t%%zmm13,\t%%zmm13\n\t"
			"vpmulld\t%%zmm3,\t%%zmm14,\t%%zmm14\n\t"
			"vpmulld\t%%zmm3,\t%%zmm15,\t%%zmm15\n\t"
			"vpmadd231d\t128(%%r10)%{sint8%},\t%%zmm8,\t%%zmm16\n\t"              // 64 multiply-adds, y straight from the packed copy: column c at c*256 + k*16
			"vpmadd231d\t128(%%r10)%{sint8%},\t%%zmm12,\t%%zmm24\n\t"
			"vpmadd231d\t384(%%r10)%{sint8%},\t%%zmm8,\t%%zmm17\n\t"
			"vpmadd231d\t384(%%r10)%{sint8%},\t%%zmm12,\t%%zmm25\n\t"
			"vpmadd231d\t640(%%r10)%{sint8%},\t%%zmm8,\t%%zmm18\n\t"
			"vpmadd231d\t640(%%r10)%{sint8%},\t%%zmm12,\t%%zmm26\n\t"
			"vpmadd231d\t896(%%r10)%{sint8%},\t%%zmm8,\t%%zmm19\n\t"
			"vpmadd231d\t896(%%r10)%{sint8%},\t%%zmm12,\t%%zmm27\n\t"
			"vpmadd231d\t1152(%%r10)%{sint8%},\t%%zmm8,\t%%zmm20\n\t"
			"vpmadd231d\t1152(%%r10)%{sint8%},\t%%zmm12,\t%%zmm28\n\t"
			"vpmadd231d\t1408(%%r10)%{sint8%},\t%%zmm8,\t%%zmm21\n\t"
			"vpmadd231d\t1408(%%r10)%{sint8%},\t%%zmm12,\t%%zmm29\n\t"
			"vpmadd231d\t1664(%%r10)%{sint8%},\t%%zmm8,\t%%zmm22\n\t"
			"vpmadd231d\t1664(%%r10)%{sint8%},\t%%zmm12,\t%%zmm30\n\t"
			"vpmadd231d\t1920(%%r10)%{sint8%},\t%%zmm8,\t%%zmm23\n\t"
			"vpmadd231d\t1920(%%r10)%{sint8%},\t%%zmm12,\t%%zmm31\n\t"
			"vpmadd231d\t144(%%r10)%{sint8%},\t%%zmm9,\t%%zmm16\n\t"
			"vpmadd231d\t144(%%r10)%{sint8%},\t%%zmm13,\t%%zmm24\n\t"
			"vpmadd231d\t400(%%r10)%{sint8%},\t%%zmm9,\t%%zmm17\n\t"
			"vpmadd231d\t400(%%r10)%{sint8%},\t%%zmm13,\t%%zmm25\n\t"
			"vpmadd231d\t656(%%r10)%{sint8%},\t%%zmm9,\t%%zmm18\n\t"
			"vpmadd231d\t656(%%r10)%{sint8%},\t%%zmm13,\t%%zmm26\n\t"
			"vpmadd231d\t912(%%r10)%{sint8%},\t%%zmm9,\t%%zmm19\n\t"
			"vpmadd231d\t912(%%r10)%{sint8%},\t%%zmm13,\t%%zmm27\n\t"
			"vpmadd231d\t1168(%%r10)%{sint8%},\t%%zmm9,\t%%zmm20\n\t"
			"vpmadd231d\t1168(%%r10)%{sint8%},\t%%zmm13,\t%%zmm28\n\t"
			"vpmadd231d\t1424(%%r10)%{sint8%},\t%%zmm9,\t%%zmm21\n\t"
			"vpmadd231d\t1424(%%r10)%{sint8%},\t%%zmm13,\t%%zmm29\n\t"
			"vpmadd231d\t1680(%%r10)%{sint8%},\t%%zmm9,\t%%zmm22\n\t"
			"vpmadd231d\t1680(%%r10)%{sint8%},\t%%zmm13,\t%%zmm30\n\t"
			"vpmadd231d\t1936(%%r10)%{sint8%},\t%%zmm9,\t%%zmm23\n\t"
			"vpmadd231d\t1936(%%r10)%{sint8%},\t%%zmm13,\t%%zmm31\n\t"
			"vpmadd231d\t160(%%r10)%{sint8%},\t%%zmm10,\t%%zmm16\n\t"
			"vpmadd231d\t160(%%r10)%{sint8%},\t%%zmm14,\t%%zmm24\n\t"
			"vpmadd231d\t416(%%r10)%{sint8%},\t%%zmm10,\t%%zmm17\n\t"
			"vpmadd231d\t416(%%r10)%{sint8%},\t%%zmm14,\t%%zmm25\n\t"
			"vpmadd231d\t672(%%r10)%{sint8%},\t%%zmm10,\t%%zmm18\n\t"
			"vpmadd231d\t672(%%r10)%{sint8%},\t%%zmm14,\t%%zmm26\n\t"
			"vpmadd231d\t928(%%r10)%{sint8%},\t%%zmm10,\t%%zmm19\n\t"
			"vpmadd231d\t928(%%r10)%{sint8%},\t%%zmm14,\t%%zmm27\n\t"
			"vpmadd231d\t1184(%%r10)%{sint8%},\t%%zmm10,\t%%zmm20\n\t"
			"vpmadd231d\t1184(%%r10)%{sint8%},\t%%zmm14,\t%%zmm28\n\t"
			"vpmadd231d\t1440(%%r10)%{sint8%},\t%%zmm10,\t%%zmm21\n\t"
			"vpmadd231d\t1440(%%r10)%{sint8%},\t%%zmm14,\t%%zmm29\n\t"
			"vpmadd231d\t1696(%%r10)%{sint8%},\t%%zmm10,\t%%zmm22\n\t"
			"vpmadd231d\t1696(%%r10)%{sint8%},\t%%zmm14,\t%%zmm30\n\t"
			"vpmadd231d\t1952(%%r10)%{sint8%},\t%%zmm10,\t%%zmm23\n\t"
			"vpmadd231d\t1952(%%r10)%{sint8%},\t%%zmm14,\t%%zmm31\n\t"
			"vpmadd231d\t176(%%r10)%{sint8%},\t%%zmm11,\t%%zmm16\n\t"
			"vpmadd231d\t176(%%r10)%{sint8%},\t%%zmm15,\t%%zmm24\n\t"
			"vpmadd231d\t432(%%r10)%{sint8%},\t%%zmm11,\t%%zmm17\n\t"
			"vpmadd231d\t432(%%r10)%{sint8%},\t%%zmm15,\t%%zmm25\n\t"
			"vpmadd231d\t688(%%r10)%{sint8%},\t%%zmm11,\t%%zmm18\n\t"
			"vpmadd231d\t688(%%r10)%{sint8%},\t%%zmm15,\t%%zmm26\n\t"
			"vpmadd231d\t944(%%r10)%{sint8%},\t%%zmm11,\t%%zmm19\n\t"
			"vpmadd231d\t944(%%r10)%{sint8%},\t%%zmm15,\t%%zmm27\n\t"
			"vpmadd231d\t1200(%%r10)%{sint8%},\t%%zmm11,\t%%zmm20\n\t"
			"vpmadd231d\t1200(%%r10)%{sint8%},\t%%zmm15,\t%%zmm28\n\t"
			"vpmadd231d\t1456(%%r10)%{sint8%},\t%%zmm11,\t%%zmm21\n\t"
			"vpmadd231d\t1456(%%r10)%{sint8%},\t%%zmm15,\t%%zmm29\n\t"
			"vpmadd231d\t1712(%%r10)%{sint8%},\t%%zmm11,\t%%zmm22\n\t"
			"vpmadd231d\t1712(%%r10)%{sint8%},\t%%zmm15,\t%%zmm30\n\t"
			"vpmadd231d\t1968(%%r10)%{sint8%},\t%%zmm11,\t%%zmm23\n\t"
			"vpmadd231d\t1968(%%r10)%{sint8%},\t%%zmm15,\t%%zmm31\n\t"
			"vloadunpackld\t144(%[X0])%{uint16%},\t%%zmm0\n\t"                    // vH word C of x0: the low 4 bits of groups 12-15
			"vloadunpackhd\t208(%[X0])%{uint16%},\t%%zmm0\n\t"
			"vloadunpackld\t144(%[X1])%{uint16%},\t%%zmm1\n\t"                    // and of x1
			"vloadunpackhd\t208(%[X1])%{uint16%},\t%%zmm1\n\t"
			"vptestmd\t0(%%r13)%{1to16%},\t%%zmm4,\t%%k1\n\t"                     // the 5th bits: groups 12, 13 from A, 14, 15 from B
			"vptestmd\t4(%%r13)%{1to16%},\t%%zmm4,\t%%k2\n\t"
			"vptestmd\t0(%%r13)%{1to16%},\t%%zmm6,\t%%k3\n\t"
			"vptestmd\t4(%%r13)%{1to16%},\t%%zmm6,\t%%k4\n\t"
			"vptestmd\t0(%%r13)%{1to16%},\t%%zmm5,\t%%k5\n\t"
			"vptestmd\t4(%%r13)%{1to16%},\t%%zmm5,\t%%k6\n\t"
			"vptestmd\t0(%%r13)%{1to16%},\t%%zmm7,\t%%k7\n\t"
			"vpandd\t%[LOW]%{1to16%},\t%%zmm0,\t%%zmm8\n\t"
			"vpsrld\t$4,\t%%zmm0,\t%%zmm9\n\t"
			"vpandd\t%[LOW]%{1to16%},\t%%zmm9,\t%%zmm9\n\t"
			"vpsrld\t$8,\t%%zmm0,\t%%zmm10\n\t"
			"vpandd\t%[LOW]%{1to16%},\t%%zmm10,\t%%zmm10\n\t"
			"vpsrld\t$12,\t%%zmm0,\t%%zmm11\n\t"
			"vpandd\t%[LOW]%{1to16%},\t%%zmm1,\t%%zmm12\n\t"
			"vpsrld\t$4,\t%%zmm1,\t%%zmm13\n\t"
			"vpandd\t%[LOW]%{1to16%},\t%%zmm13,\t%%zmm13\n\t"
			"vpsrld\t$8,\t%%zmm1,\t%%zmm14\n\t"
			"vpandd\t%[LOW]%{1to16%},\t%%zmm14,\t%%zmm14\n\t"
			"vpsrld\t$12,\t%%zmm1,\t%%zmm15\n\t"
			"vpord\t%[BIT5]%{1to16%},\t%%zmm8,\t%%zmm8%{%%k1%}\n\t"
			"vpord\t%[BIT5]%{1to16%},\t%%zmm9,\t%%zmm9%{%%k2%}\n\t"
			"vpord\t%[BIT5]%{1to16%},\t%%zmm10,\t%%zmm10%{%%k3%}\n\t"
			"vpord\t%[BIT5]%{1to16%},\t%%zmm11,\t%%zmm11%{%%k4%}\n\t"
			"vptestmd\t4(%%r13)%{1to16%},\t%%zmm7,\t%%k1\n\t"
			"vpord\t%[BIT5]%{1to16%},\t%%zmm12,\t%%zmm12%{%%k5%}\n\t"
			"vpord\t%[BIT5]%{1to16%},\t%%zmm13,\t%%zmm13%{%%k6%}\n\t"
			"vpord\t%[BIT5]%{1to16%},\t%%zmm14,\t%%zmm14%{%%k7%}\n\t"
			"vpord\t%[BIT5]%{1to16%},\t%%zmm15,\t%%zmm15%{%%k1%}\n\t"
			"vpbroadcastd\t6(%%r12)%{uint8%},\t%%zmm0\n\t"                       // x0: scale of values 0-31
			"vpbroadcastd\t7(%%r12)%{uint8%},\t%%zmm1\n\t"                      // x0: scale of values 32-63
			"vpbroadcastd\t22(%%r12)%{uint8%},\t%%zmm2\n\t"                     // x1: the same
			"vpbroadcastd\t23(%%r12)%{uint8%},\t%%zmm3\n\t"
			"vpmulld\t%%zmm0,\t%%zmm8,\t%%zmm8\n\t"                             // scale once, for all eight columns
			"vpmulld\t%%zmm0,\t%%zmm9,\t%%zmm9\n\t"
			"vpmulld\t%%zmm1,\t%%zmm10,\t%%zmm10\n\t"
			"vpmulld\t%%zmm1,\t%%zmm11,\t%%zmm11\n\t"
			"vpmulld\t%%zmm2,\t%%zmm12,\t%%zmm12\n\t"
			"vpmulld\t%%zmm2,\t%%zmm13,\t%%zmm13\n\t"
			"vpmulld\t%%zmm3,\t%%zmm14,\t%%zmm14\n\t"
			"vpmulld\t%%zmm3,\t%%zmm15,\t%%zmm15\n\t"
			"vpmadd231d\t192(%%r10)%{sint8%},\t%%zmm8,\t%%zmm16\n\t"              // 64 multiply-adds, y straight from the packed copy: column c at c*256 + k*16
			"vpmadd231d\t192(%%r10)%{sint8%},\t%%zmm12,\t%%zmm24\n\t"
			"vpmadd231d\t448(%%r10)%{sint8%},\t%%zmm8,\t%%zmm17\n\t"
			"vpmadd231d\t448(%%r10)%{sint8%},\t%%zmm12,\t%%zmm25\n\t"
			"vpmadd231d\t704(%%r10)%{sint8%},\t%%zmm8,\t%%zmm18\n\t"
			"vpmadd231d\t704(%%r10)%{sint8%},\t%%zmm12,\t%%zmm26\n\t"
			"vpmadd231d\t960(%%r10)%{sint8%},\t%%zmm8,\t%%zmm19\n\t"
			"vpmadd231d\t960(%%r10)%{sint8%},\t%%zmm12,\t%%zmm27\n\t"
			"vpmadd231d\t1216(%%r10)%{sint8%},\t%%zmm8,\t%%zmm20\n\t"
			"vpmadd231d\t1216(%%r10)%{sint8%},\t%%zmm12,\t%%zmm28\n\t"
			"vpmadd231d\t1472(%%r10)%{sint8%},\t%%zmm8,\t%%zmm21\n\t"
			"vpmadd231d\t1472(%%r10)%{sint8%},\t%%zmm12,\t%%zmm29\n\t"
			"vpmadd231d\t1728(%%r10)%{sint8%},\t%%zmm8,\t%%zmm22\n\t"
			"vpmadd231d\t1728(%%r10)%{sint8%},\t%%zmm12,\t%%zmm30\n\t"
			"vpmadd231d\t1984(%%r10)%{sint8%},\t%%zmm8,\t%%zmm23\n\t"
			"vpmadd231d\t1984(%%r10)%{sint8%},\t%%zmm12,\t%%zmm31\n\t"
			"vpmadd231d\t208(%%r10)%{sint8%},\t%%zmm9,\t%%zmm16\n\t"
			"vpmadd231d\t208(%%r10)%{sint8%},\t%%zmm13,\t%%zmm24\n\t"
			"vpmadd231d\t464(%%r10)%{sint8%},\t%%zmm9,\t%%zmm17\n\t"
			"vpmadd231d\t464(%%r10)%{sint8%},\t%%zmm13,\t%%zmm25\n\t"
			"vpmadd231d\t720(%%r10)%{sint8%},\t%%zmm9,\t%%zmm18\n\t"
			"vpmadd231d\t720(%%r10)%{sint8%},\t%%zmm13,\t%%zmm26\n\t"
			"vpmadd231d\t976(%%r10)%{sint8%},\t%%zmm9,\t%%zmm19\n\t"
			"vpmadd231d\t976(%%r10)%{sint8%},\t%%zmm13,\t%%zmm27\n\t"
			"vpmadd231d\t1232(%%r10)%{sint8%},\t%%zmm9,\t%%zmm20\n\t"
			"vpmadd231d\t1232(%%r10)%{sint8%},\t%%zmm13,\t%%zmm28\n\t"
			"vpmadd231d\t1488(%%r10)%{sint8%},\t%%zmm9,\t%%zmm21\n\t"
			"vpmadd231d\t1488(%%r10)%{sint8%},\t%%zmm13,\t%%zmm29\n\t"
			"vpmadd231d\t1744(%%r10)%{sint8%},\t%%zmm9,\t%%zmm22\n\t"
			"vpmadd231d\t1744(%%r10)%{sint8%},\t%%zmm13,\t%%zmm30\n\t"
			"vpmadd231d\t2000(%%r10)%{sint8%},\t%%zmm9,\t%%zmm23\n\t"
			"vpmadd231d\t2000(%%r10)%{sint8%},\t%%zmm13,\t%%zmm31\n\t"
			"vpmadd231d\t224(%%r10)%{sint8%},\t%%zmm10,\t%%zmm16\n\t"
			"vpmadd231d\t224(%%r10)%{sint8%},\t%%zmm14,\t%%zmm24\n\t"
			"vpmadd231d\t480(%%r10)%{sint8%},\t%%zmm10,\t%%zmm17\n\t"
			"vpmadd231d\t480(%%r10)%{sint8%},\t%%zmm14,\t%%zmm25\n\t"
			"vpmadd231d\t736(%%r10)%{sint8%},\t%%zmm10,\t%%zmm18\n\t"
			"vpmadd231d\t736(%%r10)%{sint8%},\t%%zmm14,\t%%zmm26\n\t"
			"vpmadd231d\t992(%%r10)%{sint8%},\t%%zmm10,\t%%zmm19\n\t"
			"vpmadd231d\t992(%%r10)%{sint8%},\t%%zmm14,\t%%zmm27\n\t"
			"vpmadd231d\t1248(%%r10)%{sint8%},\t%%zmm10,\t%%zmm20\n\t"
			"vpmadd231d\t1248(%%r10)%{sint8%},\t%%zmm14,\t%%zmm28\n\t"
			"vpmadd231d\t1504(%%r10)%{sint8%},\t%%zmm10,\t%%zmm21\n\t"
			"vpmadd231d\t1504(%%r10)%{sint8%},\t%%zmm14,\t%%zmm29\n\t"
			"vpmadd231d\t1760(%%r10)%{sint8%},\t%%zmm10,\t%%zmm22\n\t"
			"vpmadd231d\t1760(%%r10)%{sint8%},\t%%zmm14,\t%%zmm30\n\t"
			"vpmadd231d\t2016(%%r10)%{sint8%},\t%%zmm10,\t%%zmm23\n\t"
			"vpmadd231d\t2016(%%r10)%{sint8%},\t%%zmm14,\t%%zmm31\n\t"
			"vpmadd231d\t240(%%r10)%{sint8%},\t%%zmm11,\t%%zmm16\n\t"
			"vpmadd231d\t240(%%r10)%{sint8%},\t%%zmm15,\t%%zmm24\n\t"
			"vpmadd231d\t496(%%r10)%{sint8%},\t%%zmm11,\t%%zmm17\n\t"
			"vpmadd231d\t496(%%r10)%{sint8%},\t%%zmm15,\t%%zmm25\n\t"
			"vpmadd231d\t752(%%r10)%{sint8%},\t%%zmm11,\t%%zmm18\n\t"
			"vpmadd231d\t752(%%r10)%{sint8%},\t%%zmm15,\t%%zmm26\n\t"
			"vpmadd231d\t1008(%%r10)%{sint8%},\t%%zmm11,\t%%zmm19\n\t"
			"vpmadd231d\t1008(%%r10)%{sint8%},\t%%zmm15,\t%%zmm27\n\t"
			"vpmadd231d\t1264(%%r10)%{sint8%},\t%%zmm11,\t%%zmm20\n\t"
			"vpmadd231d\t1264(%%r10)%{sint8%},\t%%zmm15,\t%%zmm28\n\t"
			"vpmadd231d\t1520(%%r10)%{sint8%},\t%%zmm11,\t%%zmm21\n\t"
			"vpmadd231d\t1520(%%r10)%{sint8%},\t%%zmm15,\t%%zmm29\n\t"
			"vpmadd231d\t1776(%%r10)%{sint8%},\t%%zmm11,\t%%zmm22\n\t"
			"vpmadd231d\t1776(%%r10)%{sint8%},\t%%zmm15,\t%%zmm30\n\t"
			"vpmadd231d\t2032(%%r10)%{sint8%},\t%%zmm11,\t%%zmm23\n\t"
			"vpmadd231d\t2032(%%r10)%{sint8%},\t%%zmm15,\t%%zmm31\n\t"
			"lea\t1024(%[RES]),\t%%r12\n\t"                                     // back to the scratch: the mins are at 8(r12) and 24(r12)
			"vbroadcastss\t(%[X0])%{float16%},\t%%zmm4\n\t"                     // x0->d
			"vbroadcastss\t(%[X1])%{float16%},\t%%zmm5\n\t"                     // x1->d
			"vbroadcastss\t2(%[X0])%{float16%},\t%%zmm6\n\t"                    // x0->dmin
			"vbroadcastss\t2(%[X1])%{float16%},\t%%zmm7\n\t"                    // x1->dmin
			"mov\t$0x5555,\t%%ecx\n\t"                                          // the even lanes
			"kmov\t%%ecx,\t%%k1\n\t"
			"vpxord\t%%zmm8,\t%%zmm8,\t%%zmm8\n\t"                              // the odd lanes stay 0
			"vpxord\t%%zmm9,\t%%zmm9,\t%%zmm9\n\t"
			"vloadunpackld\t8(%%r12)%{uint8%},\t%%zmm8%{%%k1%}\n\t"             // x0: mins[k] in lane 2k
			"vloadunpackhd\t72(%%r12)%{uint8%},\t%%zmm8%{%%k1%}\n\t"
			"vloadunpackld\t24(%%r12)%{uint8%},\t%%zmm9%{%%k1%}\n\t"            // x1: the same
			"vloadunpackhd\t88(%%r12)%{uint8%},\t%%zmm9%{%%k1%}\n\t"
			"mov\t%[Y0],\t%%r11\n\t"                                            // r11: y_c, for its d (0) and bsums (260)
			"vbroadcastss\t(%%r11),\t%%zmm0\n\t"                                // column 0: res[0] (x0.y0) and res[1] (x1.y0)
			"vmulps\t%%zmm0,\t%%zmm4,\t%%zmm1\n\t"                              // x0->d * y->d
			"vmulps\t%%zmm0,\t%%zmm5,\t%%zmm2\n\t"
			"vmulps\t%%zmm0,\t%%zmm6,\t%%zmm3\n\t"                              // x0->dmin * y->d
			"vmulps\t%%zmm0,\t%%zmm7,\t%%zmm10\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm16,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm24,\t%%zmm12\n\t"
			"vmovaps\t0(%[RES]),\t%%zmm13\n\t"
			"vmovaps\t64(%[RES]),\t%%zmm14\n\t"
			"vfmadd231ps\t%%zmm1,\t%%zmm11,\t%%zmm13\n\t"
			"vfmadd231ps\t%%zmm2,\t%%zmm12,\t%%zmm14\n\t"
			"vloadunpackld\t260(%%r11)%{sint16%},\t%%zmm15\n\t"                 // y->bsums, 16 x int16 as int32
			"vloadunpackhd\t324(%%r11)%{sint16%},\t%%zmm15\n\t"
			"vpaddd\t%%zmm15%{cdab%},\t%%zmm15,\t%%zmm15\n\t"                   // lane 2k: bsums[2k] + bsums[2k+1]
			"vpmulld\t%%zmm8,\t%%zmm15,\t%%zmm11\n\t"
			"vpmulld\t%%zmm9,\t%%zmm15,\t%%zmm12\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm11,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm12,\t%%zmm12\n\t"
			"vfnmadd231ps\t%%zmm3,\t%%zmm11,\t%%zmm13\n\t"                      // res -= dmin * y->d * that
			"vfnmadd231ps\t%%zmm10,\t%%zmm12,\t%%zmm14\n\t"
			"vmovaps\t%%zmm13,\t0(%[RES])\n\t"
			"vmovaps\t%%zmm14,\t64(%[RES])\n\t"
			"add\t%[BY],\t%%r11\n\t"
			"vbroadcastss\t(%%r11),\t%%zmm0\n\t"                                // column 1: res[2] (x0.y1) and res[3] (x1.y1)
			"vmulps\t%%zmm0,\t%%zmm4,\t%%zmm1\n\t"
			"vmulps\t%%zmm0,\t%%zmm5,\t%%zmm2\n\t"
			"vmulps\t%%zmm0,\t%%zmm6,\t%%zmm3\n\t"
			"vmulps\t%%zmm0,\t%%zmm7,\t%%zmm10\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm17,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm25,\t%%zmm12\n\t"
			"vmovaps\t128(%[RES]),\t%%zmm13\n\t"
			"vmovaps\t192(%[RES]),\t%%zmm14\n\t"
			"vfmadd231ps\t%%zmm1,\t%%zmm11,\t%%zmm13\n\t"
			"vfmadd231ps\t%%zmm2,\t%%zmm12,\t%%zmm14\n\t"
			"vloadunpackld\t260(%%r11)%{sint16%},\t%%zmm15\n\t"
			"vloadunpackhd\t324(%%r11)%{sint16%},\t%%zmm15\n\t"
			"vpaddd\t%%zmm15%{cdab%},\t%%zmm15,\t%%zmm15\n\t"
			"vpmulld\t%%zmm8,\t%%zmm15,\t%%zmm11\n\t"
			"vpmulld\t%%zmm9,\t%%zmm15,\t%%zmm12\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm11,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm12,\t%%zmm12\n\t"
			"vfnmadd231ps\t%%zmm3,\t%%zmm11,\t%%zmm13\n\t"
			"vfnmadd231ps\t%%zmm10,\t%%zmm12,\t%%zmm14\n\t"
			"vmovaps\t%%zmm13,\t128(%[RES])\n\t"
			"vmovaps\t%%zmm14,\t192(%[RES])\n\t"
			"add\t%[BY],\t%%r11\n\t"
			"vbroadcastss\t(%%r11),\t%%zmm0\n\t"                                // column 2: res[4] (x0.y2) and res[5] (x1.y2)
			"vmulps\t%%zmm0,\t%%zmm4,\t%%zmm1\n\t"
			"vmulps\t%%zmm0,\t%%zmm5,\t%%zmm2\n\t"
			"vmulps\t%%zmm0,\t%%zmm6,\t%%zmm3\n\t"
			"vmulps\t%%zmm0,\t%%zmm7,\t%%zmm10\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm18,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm26,\t%%zmm12\n\t"
			"vmovaps\t256(%[RES]),\t%%zmm13\n\t"
			"vmovaps\t320(%[RES]),\t%%zmm14\n\t"
			"vfmadd231ps\t%%zmm1,\t%%zmm11,\t%%zmm13\n\t"
			"vfmadd231ps\t%%zmm2,\t%%zmm12,\t%%zmm14\n\t"
			"vloadunpackld\t260(%%r11)%{sint16%},\t%%zmm15\n\t"
			"vloadunpackhd\t324(%%r11)%{sint16%},\t%%zmm15\n\t"
			"vpaddd\t%%zmm15%{cdab%},\t%%zmm15,\t%%zmm15\n\t"
			"vpmulld\t%%zmm8,\t%%zmm15,\t%%zmm11\n\t"
			"vpmulld\t%%zmm9,\t%%zmm15,\t%%zmm12\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm11,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm12,\t%%zmm12\n\t"
			"vfnmadd231ps\t%%zmm3,\t%%zmm11,\t%%zmm13\n\t"
			"vfnmadd231ps\t%%zmm10,\t%%zmm12,\t%%zmm14\n\t"
			"vmovaps\t%%zmm13,\t256(%[RES])\n\t"
			"vmovaps\t%%zmm14,\t320(%[RES])\n\t"
			"add\t%[BY],\t%%r11\n\t"
			"vbroadcastss\t(%%r11),\t%%zmm0\n\t"                                // column 3: res[6] (x0.y3) and res[7] (x1.y3)
			"vmulps\t%%zmm0,\t%%zmm4,\t%%zmm1\n\t"
			"vmulps\t%%zmm0,\t%%zmm5,\t%%zmm2\n\t"
			"vmulps\t%%zmm0,\t%%zmm6,\t%%zmm3\n\t"
			"vmulps\t%%zmm0,\t%%zmm7,\t%%zmm10\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm19,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm27,\t%%zmm12\n\t"
			"vmovaps\t384(%[RES]),\t%%zmm13\n\t"
			"vmovaps\t448(%[RES]),\t%%zmm14\n\t"
			"vfmadd231ps\t%%zmm1,\t%%zmm11,\t%%zmm13\n\t"
			"vfmadd231ps\t%%zmm2,\t%%zmm12,\t%%zmm14\n\t"
			"vloadunpackld\t260(%%r11)%{sint16%},\t%%zmm15\n\t"
			"vloadunpackhd\t324(%%r11)%{sint16%},\t%%zmm15\n\t"
			"vpaddd\t%%zmm15%{cdab%},\t%%zmm15,\t%%zmm15\n\t"
			"vpmulld\t%%zmm8,\t%%zmm15,\t%%zmm11\n\t"
			"vpmulld\t%%zmm9,\t%%zmm15,\t%%zmm12\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm11,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm12,\t%%zmm12\n\t"
			"vfnmadd231ps\t%%zmm3,\t%%zmm11,\t%%zmm13\n\t"
			"vfnmadd231ps\t%%zmm10,\t%%zmm12,\t%%zmm14\n\t"
			"vmovaps\t%%zmm13,\t384(%[RES])\n\t"
			"vmovaps\t%%zmm14,\t448(%[RES])\n\t"
			"add\t%[BY],\t%%r11\n\t"
			"vbroadcastss\t(%%r11),\t%%zmm0\n\t"                                // column 4: res[8] (x0.y4) and res[9] (x1.y4)
			"vmulps\t%%zmm0,\t%%zmm4,\t%%zmm1\n\t"
			"vmulps\t%%zmm0,\t%%zmm5,\t%%zmm2\n\t"
			"vmulps\t%%zmm0,\t%%zmm6,\t%%zmm3\n\t"
			"vmulps\t%%zmm0,\t%%zmm7,\t%%zmm10\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm20,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm28,\t%%zmm12\n\t"
			"vmovaps\t512(%[RES]),\t%%zmm13\n\t"
			"vmovaps\t576(%[RES]),\t%%zmm14\n\t"
			"vfmadd231ps\t%%zmm1,\t%%zmm11,\t%%zmm13\n\t"
			"vfmadd231ps\t%%zmm2,\t%%zmm12,\t%%zmm14\n\t"
			"vloadunpackld\t260(%%r11)%{sint16%},\t%%zmm15\n\t"
			"vloadunpackhd\t324(%%r11)%{sint16%},\t%%zmm15\n\t"
			"vpaddd\t%%zmm15%{cdab%},\t%%zmm15,\t%%zmm15\n\t"
			"vpmulld\t%%zmm8,\t%%zmm15,\t%%zmm11\n\t"
			"vpmulld\t%%zmm9,\t%%zmm15,\t%%zmm12\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm11,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm12,\t%%zmm12\n\t"
			"vfnmadd231ps\t%%zmm3,\t%%zmm11,\t%%zmm13\n\t"
			"vfnmadd231ps\t%%zmm10,\t%%zmm12,\t%%zmm14\n\t"
			"vmovaps\t%%zmm13,\t512(%[RES])\n\t"
			"vmovaps\t%%zmm14,\t576(%[RES])\n\t"
			"add\t%[BY],\t%%r11\n\t"
			"vbroadcastss\t(%%r11),\t%%zmm0\n\t"                                // column 5: res[10] (x0.y5) and res[11] (x1.y5)
			"vmulps\t%%zmm0,\t%%zmm4,\t%%zmm1\n\t"
			"vmulps\t%%zmm0,\t%%zmm5,\t%%zmm2\n\t"
			"vmulps\t%%zmm0,\t%%zmm6,\t%%zmm3\n\t"
			"vmulps\t%%zmm0,\t%%zmm7,\t%%zmm10\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm21,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm29,\t%%zmm12\n\t"
			"vmovaps\t640(%[RES]),\t%%zmm13\n\t"
			"vmovaps\t704(%[RES]),\t%%zmm14\n\t"
			"vfmadd231ps\t%%zmm1,\t%%zmm11,\t%%zmm13\n\t"
			"vfmadd231ps\t%%zmm2,\t%%zmm12,\t%%zmm14\n\t"
			"vloadunpackld\t260(%%r11)%{sint16%},\t%%zmm15\n\t"
			"vloadunpackhd\t324(%%r11)%{sint16%},\t%%zmm15\n\t"
			"vpaddd\t%%zmm15%{cdab%},\t%%zmm15,\t%%zmm15\n\t"
			"vpmulld\t%%zmm8,\t%%zmm15,\t%%zmm11\n\t"
			"vpmulld\t%%zmm9,\t%%zmm15,\t%%zmm12\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm11,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm12,\t%%zmm12\n\t"
			"vfnmadd231ps\t%%zmm3,\t%%zmm11,\t%%zmm13\n\t"
			"vfnmadd231ps\t%%zmm10,\t%%zmm12,\t%%zmm14\n\t"
			"vmovaps\t%%zmm13,\t640(%[RES])\n\t"
			"vmovaps\t%%zmm14,\t704(%[RES])\n\t"
			"add\t%[BY],\t%%r11\n\t"
			"vbroadcastss\t(%%r11),\t%%zmm0\n\t"                                // column 6: res[12] (x0.y6) and res[13] (x1.y6)
			"vmulps\t%%zmm0,\t%%zmm4,\t%%zmm1\n\t"
			"vmulps\t%%zmm0,\t%%zmm5,\t%%zmm2\n\t"
			"vmulps\t%%zmm0,\t%%zmm6,\t%%zmm3\n\t"
			"vmulps\t%%zmm0,\t%%zmm7,\t%%zmm10\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm22,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm30,\t%%zmm12\n\t"
			"vmovaps\t768(%[RES]),\t%%zmm13\n\t"
			"vmovaps\t832(%[RES]),\t%%zmm14\n\t"
			"vfmadd231ps\t%%zmm1,\t%%zmm11,\t%%zmm13\n\t"
			"vfmadd231ps\t%%zmm2,\t%%zmm12,\t%%zmm14\n\t"
			"vloadunpackld\t260(%%r11)%{sint16%},\t%%zmm15\n\t"
			"vloadunpackhd\t324(%%r11)%{sint16%},\t%%zmm15\n\t"
			"vpaddd\t%%zmm15%{cdab%},\t%%zmm15,\t%%zmm15\n\t"
			"vpmulld\t%%zmm8,\t%%zmm15,\t%%zmm11\n\t"
			"vpmulld\t%%zmm9,\t%%zmm15,\t%%zmm12\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm11,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm12,\t%%zmm12\n\t"
			"vfnmadd231ps\t%%zmm3,\t%%zmm11,\t%%zmm13\n\t"
			"vfnmadd231ps\t%%zmm10,\t%%zmm12,\t%%zmm14\n\t"
			"vmovaps\t%%zmm13,\t768(%[RES])\n\t"
			"vmovaps\t%%zmm14,\t832(%[RES])\n\t"
			"add\t%[BY],\t%%r11\n\t"
			"vbroadcastss\t(%%r11),\t%%zmm0\n\t"                                // column 7: res[14] (x0.y7) and res[15] (x1.y7)
			"vmulps\t%%zmm0,\t%%zmm4,\t%%zmm1\n\t"
			"vmulps\t%%zmm0,\t%%zmm5,\t%%zmm2\n\t"
			"vmulps\t%%zmm0,\t%%zmm6,\t%%zmm3\n\t"
			"vmulps\t%%zmm0,\t%%zmm7,\t%%zmm10\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm23,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm31,\t%%zmm12\n\t"
			"vmovaps\t896(%[RES]),\t%%zmm13\n\t"
			"vmovaps\t960(%[RES]),\t%%zmm14\n\t"
			"vfmadd231ps\t%%zmm1,\t%%zmm11,\t%%zmm13\n\t"
			"vfmadd231ps\t%%zmm2,\t%%zmm12,\t%%zmm14\n\t"
			"vloadunpackld\t260(%%r11)%{sint16%},\t%%zmm15\n\t"
			"vloadunpackhd\t324(%%r11)%{sint16%},\t%%zmm15\n\t"
			"vpaddd\t%%zmm15%{cdab%},\t%%zmm15,\t%%zmm15\n\t"
			"vpmulld\t%%zmm8,\t%%zmm15,\t%%zmm11\n\t"
			"vpmulld\t%%zmm9,\t%%zmm15,\t%%zmm12\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm11,\t%%zmm11\n\t"
			"vcvtfxpntdq2ps\t$0,%%zmm12,\t%%zmm12\n\t"
			"vfnmadd231ps\t%%zmm3,\t%%zmm11,\t%%zmm13\n\t"
			"vfnmadd231ps\t%%zmm10,\t%%zmm12,\t%%zmm14\n\t"
			"vmovaps\t%%zmm13,\t896(%[RES])\n\t"
			"vmovaps\t%%zmm14,\t960(%[RES])\n\t"
			:
			: [X0]    "r" (x0),
			  [X1]    "r" (x1),
			  [Y0]    "r" (y0),
			  [BY]    "r" (by),
			  [YQ]    "r" (yq),
			  [RES]   "r" (res),
			  [MASK]  "m" (mask4),
			  [MASK6] "m" (mask6),
			  [LOW]   "m" (low32),
			  [BIT5]  "m" (bit532),
			  [M5]    "m" (m532),
			  [BITS]  "m" (bits),
			  [IDXA]  "m" (idxA),
			  [IDXB]  "m" (idxB)
			: "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7",
			  "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15",
			  "zmm16", "zmm17", "zmm18", "zmm19", "zmm20", "zmm21", "zmm22", "zmm23",
			  "zmm24", "zmm25", "zmm26", "zmm27", "zmm28", "zmm29", "zmm30", "zmm31",
			  "k1", "k2", "k3", "k4", "k5", "k6", "k7", "cc", "ecx", "r10", "r11", "r12", "r13", "memory");
}


// 2x8a_rows for vH weights: the same, with GGML_Q5K_Q8K_BLOCK_FMA_2x8A_VH.
void ggml_vec_dot_q5_K_q8_K_2x8a_rows_vh(int n, int np, float * restrict s, size_t bs, size_t sp, const void * restrict vx, size_t bx, size_t bxp, const void * restrict vy, size_t by, const void * restrict yq);
void ggml_vec_dot_q5_K_q8_K_2x8a_rows_vh(int n, int np, float * restrict s, size_t bs, size_t sp, const void * restrict vx, size_t bx, size_t bxp, const void * restrict vy, size_t by, const void * restrict yq)
{
  const int nb = n / QK_K;

  struct knc_acc8 {
    float32x16_t sums[16];
    int32_t      scratch[32];   // the block kernel uses the 128 bytes after sums[15]
  };
  struct knc_acc8 acc[4] __attribute__((aligned(64)));

  for (int p0 = 0; p0 < np; p0 += 4) {
    const int pn = np - p0 < 4 ? np - p0 : 4;
    for (int p = 0; p < pn; ++p) {
      for (int k = 0; k < 16; ++k) GGML_F32x16_VEC_ZERO(&acc[p].sums[k]);
    }
    for (int i = 0; i < nb; ++i) {
      const block_q8_K * y0  = (const block_q8_K *) vy + i;
      const uint8_t *    yqi = (const uint8_t *) yq + (size_t) i * 2048;
      for (int p = 0; p < pn; ++p) {
        const uint8_t *    xp = (const uint8_t *) vx + (size_t) (p0 + p) * bxp;
        const block_q5_K * x0 = (const block_q5_K *) xp + i;
        const block_q5_K * x1 = (const block_q5_K *) (xp + bx) + i;
        GGML_Q5K_Q8K_BLOCK_FMA_2x8A_VH(x0, x1, y0, by, yqi, acc[p].sums);
      }
    }
    for (int p = 0; p < pn; ++p) {
      for (int c = 0; c < 8; ++c) {
        for (int r = 0; r < 2; ++r) {
          float sum = 0.0f;
          for (int l = 0; l < GGML_F32_EPR; ++l) sum += ((float *) &acc[p].sums[2*c + r])[l];
          s[(size_t) (p0 + p) * sp + c*bs + r] = sum;
        }
      }
    }
  }
}
 
// Like ggml_vec_dot_q5_K_q8_K_2x4, with the 8 bit values of the four columns taken from yq
// (packed by ggml_knc_pack_q8_K_qs_4). The results are bit-identical: only the loads differ.
void ggml_vec_dot_q5_K_q8_K_2x4a(int n, float * restrict s, size_t bs, const void * restrict vx, size_t bx, const void * restrict vy, size_t by, const void * restrict yq);
void ggml_vec_dot_q5_K_q8_K_2x4a(int n, float * restrict s, size_t bs, const void * restrict vx, size_t bx, const void * restrict vy, size_t by, const void * restrict yq)
{
  const block_q5_K * restrict x0 = vx;
  const block_q5_K * restrict x1 = (const block_q5_K *) ((const uint8_t *) vx + bx);
  const block_q8_K * restrict y0 = vy;

  const int nb = n / QK_K;

  struct {
    float32x16_t sums[8];
    int32_t      scratch[16];
  } acc __attribute__((aligned(64)));

  for (int k = 0; k < 8; ++k) GGML_F32x16_VEC_ZERO(&acc.sums[k]);

  for (int i = 0; i < nb; ++i) {
    GGML_Q5K_Q8K_BLOCK_FMA_2x4A(&x0[i], &x1[i], &y0[i], by, (const uint8_t *) yq + (size_t) i * 1024, acc.sums);
  }

  for (int c = 0; c < 4; ++c) {
    for (int r = 0; r < 2; ++r) {
      float sum = 0.0f;
      for (int l = 0; l < GGML_F32_EPR; ++l) sum += ((float *) &acc.sums[2*c + r])[l];
      s[c*bs + r] = sum;
    }
  }
}

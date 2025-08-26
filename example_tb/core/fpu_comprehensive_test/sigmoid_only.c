/*
 * Copyright 2025 OpenHW Group
 * 
 * Sigmoid Function FPU Performance Test
 * Tests the mathematical formula: sigmoid(x) = 1 / (1 + e^(-x))
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>

// Enable performance counters
static inline void enable_counters(void) {
    // Clear mcountinhibit to enable all counters
    asm volatile ("csrw 0x320, %0" : : "r" (0x0));
}

// Cycle counting functions
static inline uint64_t read_cycles(void) {
    uint32_t cycles_lo, cycles_hi0, cycles_hi1;
    asm volatile ("rdcycleh %0" : "=r" (cycles_hi0));
    asm volatile ("rdcycle %0" : "=r" (cycles_lo));
    asm volatile ("rdcycleh %0" : "=r" (cycles_hi1));
    
    if (cycles_hi0 != cycles_hi1) {
        asm volatile ("rdcycle %0" : "=r" (cycles_lo));
    }
    
    return ((uint64_t)cycles_hi1 << 32) | cycles_lo;
}

// Function to print cycle measurement results
void print_cycle_result(const char* operation_name, uint64_t total_cycles, int iterations) {
    double avg_cycles = (double)total_cycles / iterations;
    printf("%s: %llu total cycles, %.2f avg cycles per operation\n", 
           operation_name, total_cycles, avg_cycles);
}

// Sigmoid function implementation using mathematical formula
// sigmoid(x) = 1 / (1 + e^(-x))
static inline float sigmoid(float x) {
    // Clamp x to prevent overflow in expf
    if (x > 88.0f) return 1.0f;
    if (x < -88.0f) return 0.0f;
    
    // volatile float neg_x = -x;
    // volatile float exp_neg_x = expf(neg_x);
    // volatile float one_plus_exp = 1.0f + exp_neg_x;
    volatile float result = 1.0f / (1.0f + expf(-x));
    
    return result;
}

// ReLU function implementation
// relu(x) = max(0, x)
static inline float relu(float x) {
    return (x > 0.0f) ? x : 0.0f;
}

// Leaky ReLU function implementation
// leaky_relu(x) = max(0.01x, x) = x if x > 0, else 0.01x
static inline float leaky_relu(float x) {
    return (x > 0.0f) ? x : 0.01f * x;
}

// ELU function implementation
// elu(x) = x if x > 0, else α * (e^x - 1) where α = 1.0
static inline float elu(float x) {
    if (x > 0.0f) return x;
    if (x < -88.0f) return -1.0f; // Clamp to prevent overflow
    return expf(x) - 1.0f;
}

// SiLU (Swish) function implementation
// silu(x) = x * sigmoid(x) = x / (1 + e^(-x))
static inline float silu(float x) {
    // Clamp x to prevent overflow in expf
    if (x > 88.0f) return x;
    if (x < -88.0f) return 0.0f;
    
    volatile float result = x / (1.0f + expf(-x));
    
    return result;
}

// GELU function implementation (approximation)
// gelu(x) ≈ 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x^3)))
static inline float gelu(float x) {
    volatile float result = 0.5f * x * (1.0f + tanhf(0.797885f * (x + 0.044715f * x * x * x)));
    
    return result;
}

// Tanh function implementation
// tanh(x) = (e^x - e^(-x)) / (e^x + e^(-x))
static inline float tanh_custom(float x) {
    // Clamp x to prevent overflow
    if (x > 88.0f) return 1.0f;
    if (x < -88.0f) return -1.0f;
    
    volatile float result = (expf(x) - expf(-x)) / (expf(x) + expf(-x));
    
    return result;
}

// Mish function implementation
// mish(x) = x * tanh(softplus(x)) = x * tanh(ln(1 + e^x))
static inline float mish(float x) {
    // Clamp x to prevent overflow in expf
    if (x > 88.0f) return x; // tanh(x) ≈ 1 for large x
    if (x < -88.0f) return 0.0f;
    
    volatile float result = x * tanhf(logf(1.0f + expf(x)));
    
    return result;
}

int main(int argc, char *argv[]) {
    printf("================================================\n");
    printf("CV32E40P Activation Functions Performance Test\n");
    printf("================================================\n\n");
    
    // Enable performance counters
    enable_counters();
    
    // Test that cycle counter is working
    uint64_t test_start = read_cycles();
    for (volatile int i = 0; i < 100; i++);
    uint64_t test_end = read_cycles();
    printf("Cycle counter test: %llu cycles for 100 iterations\n\n", test_end - test_start);
    
    const int iterations = 1000;
    uint64_t start_cycles, end_cycles, total_cycles;
    volatile float result;
    
    // Test inputs for all activation functions
    volatile float test_inputs[] = {-2.0f};
    int num_inputs = 1;
    
    // Test Sigmoid Function
    // printf("\n=== Sigmoid Function Tests ===\n");
    // printf("Formula: sigmoid(x) = 1 / (1 + e^(-x))\n");
    // for (int input_idx = 0; input_idx < num_inputs; input_idx++) {
    //     volatile float input = test_inputs[input_idx];
        
    //     start_cycles = read_cycles();
    //     for (int i = 0; i < iterations; i++) {
    //         result = sigmoid(input);
    //     }
    //     end_cycles = read_cycles();
    //     total_cycles = end_cycles - start_cycles;
        
    //     printf("sigmoid(%.1f) = %.6f: %llu total cycles, %.2f avg cycles\n", 
    //            input, result, total_cycles, (double)total_cycles / iterations);
    // }
    
    // Test ReLU Function
    printf("\n=== ReLU Function Tests ===\n");
    printf("Formula: relu(x) = max(0, x)\n");
    for (int input_idx = 0; input_idx < num_inputs; input_idx++) {
        volatile float input = test_inputs[input_idx];
        
        start_cycles = read_cycles();
        for (int i = 0; i < iterations; i++) {
            result = relu(input);
        }
        end_cycles = read_cycles();
        total_cycles = end_cycles - start_cycles;
        
        printf("relu(%.1f) = %.6f: %llu total cycles, %.2f avg cycles\n", 
               input, result, total_cycles, (double)total_cycles / iterations);
    }
    
    // Test Leaky ReLU Function
    printf("\n=== Leaky ReLU Function Tests ===\n");
    printf("Formula: leaky_relu(x) = max(0.01x, x)\n");
    for (int input_idx = 0; input_idx < num_inputs; input_idx++) {
        volatile float input = test_inputs[input_idx];
        
        start_cycles = read_cycles();
        for (int i = 0; i < iterations; i++) {
            result = leaky_relu(input);
        }
        end_cycles = read_cycles();
        total_cycles = end_cycles - start_cycles;
        
        printf("leaky_relu(%.1f) = %.6f: %llu total cycles, %.2f avg cycles\n", 
               input, result, total_cycles, (double)total_cycles / iterations);
    }
    
    // Test ELU Function
    printf("\n=== ELU Function Tests ===\n");
    printf("Formula: elu(x) = x if x > 0, else e^x - 1\n");
    for (int input_idx = 0; input_idx < num_inputs; input_idx++) {
        volatile float input = test_inputs[input_idx];
        
        start_cycles = read_cycles();
        for (int i = 0; i < iterations; i++) {
            result = elu(input);
        }
        end_cycles = read_cycles();
        total_cycles = end_cycles - start_cycles;
        
        printf("elu(%.1f) = %.6f: %llu total cycles, %.2f avg cycles\n", 
               input, result, total_cycles, (double)total_cycles / iterations);
    }
    
    // Test SiLU Function
    printf("\n=== SiLU (Swish) Function Tests ===\n");
    printf("Formula: silu(x) = x * sigmoid(x)\n");
    for (int input_idx = 0; input_idx < num_inputs; input_idx++) {
        volatile float input = test_inputs[input_idx];
        
        start_cycles = read_cycles();
        for (int i = 0; i < iterations; i++) {
            result = silu(input);
        }
        end_cycles = read_cycles();
        total_cycles = end_cycles - start_cycles;
        
        printf("silu(%.1f) = %.6f: %llu total cycles, %.2f avg cycles\n", 
               input, result, total_cycles, (double)total_cycles / iterations);
    }
    
    // Test GELU Function
    printf("\n=== GELU Function Tests ===\n");
    printf("Formula: gelu(x) ≈ 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x^3)))\n");
    for (int input_idx = 0; input_idx < num_inputs; input_idx++) {
        volatile float input = test_inputs[input_idx];
        
        start_cycles = read_cycles();
        for (int i = 0; i < iterations; i++) {
            result = gelu(input);
        }
        end_cycles = read_cycles();
        total_cycles = end_cycles - start_cycles;
        
        printf("gelu(%.1f) = %.6f: %llu total cycles, %.2f avg cycles\n", 
               input, result, total_cycles, (double)total_cycles / iterations);
    }
    
    // Test Tanh Function
    printf("\n=== Tanh Function Tests ===\n");
    printf("Formula: tanh(x) = (e^x - e^(-x)) / (e^x + e^(-x))\n");
    for (int input_idx = 0; input_idx < num_inputs; input_idx++) {
        volatile float input = test_inputs[input_idx];
        
        start_cycles = read_cycles();
        for (int i = 0; i < iterations; i++) {
            result = tanh_custom(input);
        }
        end_cycles = read_cycles();
        total_cycles = end_cycles - start_cycles;
        
        printf("tanh(%.1f) = %.6f: %llu total cycles, %.2f avg cycles\n", 
               input, result, total_cycles, (double)total_cycles / iterations);
    }
    
    // Test Mish Function
    printf("\n=== Mish Function Tests ===\n");
    printf("Formula: mish(x) = x * tanh(softplus(x))\n");
    for (int input_idx = 0; input_idx < num_inputs; input_idx++) {
        volatile float input = test_inputs[input_idx];
        
        start_cycles = read_cycles();
        for (int i = 0; i < iterations; i++) {
            result = mish(input);
        }
        end_cycles = read_cycles();
        total_cycles = end_cycles - start_cycles;
        
        printf("mish(%.1f) = %.6f: %llu total cycles, %.2f avg cycles\n", 
               input, result, total_cycles, (double)total_cycles / iterations);
    }
    
    printf("\n================================================\n");
    printf("All activation function tests completed!\n");
    printf("================================================\n");
    
    return EXIT_SUCCESS;
}
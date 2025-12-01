/*
 * C wrapper to expose RawHash functions for Python ctypes.
 *
 * This creates a shared library that Python can load with ctypes.
 */

#include <stdint.h>
#include <math.h>
#include <stdlib.h>

// Comparison function for qsort
int compare_floats(const void* a, const void* b) {
    float fa = *(const float*)a;
    float fb = *(const float*)b;
    return (fa > fb) - (fa < fb);
}

// Forward declarations
float calculate_mean_of_filtered_segment(float* segment, uint32_t segment_length);
uint32_t dynamic_quantize(float signal, float fine_min, float fine_max, float fine_range, uint32_t n_buckets);

// Copy of calculate_mean_of_filtered_segment from src/revent.c:158-177
float calculate_mean_of_filtered_segment(float* segment, uint32_t segment_length) {
    if (segment_length == 0) return 0.0f;

    // Make a copy to avoid modifying original (qsort modifies array)
    float* temp = (float*)malloc(segment_length * sizeof(float));
    for (uint32_t i = 0; i < segment_length; i++) {
        temp[i] = segment[i];
    }

    // Calculate median and IQR
    qsort(temp, segment_length, sizeof(float), compare_floats);
    float q1 = temp[segment_length / 4];
    float q3 = temp[3 * segment_length / 4];
    float iqr = q3 - q1;
    float lower_bound = q1 - iqr;
    float upper_bound = q3 + iqr;

    float sum = 0.0f;
    uint32_t count = 0;
    for (uint32_t i = 0; i < segment_length; i++) {
        if (temp[i] >= lower_bound && temp[i] <= upper_bound) {
            sum += temp[i];
            count++;
        }
    }

    free(temp);
    return count > 0 ? sum / count : 0.0f;
}

// High-level wrapper that processes full read + segments -> buckets
// Matches RawHash's exact pipeline from src/revent.c:222-298 + quantization
void process_read_segments(
    const float* sig,           // Full read signal
    uint32_t s_len,             // Full read length
    const uint32_t* segment_starts,
    const uint32_t* segment_ends,
    uint32_t n_segments,
    float fine_min,
    float fine_max,
    float fine_range,
    uint32_t n_buckets,
    uint32_t* output_buckets    // Output array (caller allocates)
) {
    // Step 1: Calculate per-read mean/std from FULL signal (revent.c:240-252)
    double sum = 0.0;
    double sum2 = 0.0;
    for (uint32_t i = 0; i < s_len; ++i) {
        sum += sig[i];
        sum2 += sig[i] * sig[i];
    }

    double mean = sum / s_len;
    double variance = (sum2 / s_len) - (mean * mean);
    if (variance < 1e-6) variance = 1e-6;
    double std_dev = sqrt(variance);

    // Step 2: Find max segment length for buffer allocation
    uint32_t max_len = 0;
    for (uint32_t i = 0; i < n_segments; ++i) {
        uint32_t start = segment_starts[i] < s_len ? segment_starts[i] : s_len;
        uint32_t end = segment_ends[i] <= s_len ? segment_ends[i] : s_len;
        if (end > start) {
            uint32_t len = end - start;
            if (len > max_len) max_len = len;
        }
    }

    if (max_len == 0) return;

    float* buffer = (float*)malloc(max_len * sizeof(float));

    // Step 3: Process each segment (revent.c:273-282)
    for (uint32_t i = 0; i < n_segments; ++i) {
        uint32_t start = segment_starts[i] < s_len ? segment_starts[i] : s_len;
        uint32_t end = segment_ends[i] <= s_len ? segment_ends[i] : s_len;
        if (end <= start) {
            output_buckets[i] = 0;
            continue;
        }

        uint32_t len = end - start;

        // Normalize each sample in segment
        for (uint32_t j = 0; j < len; ++j) {
            buffer[j] = (sig[start + j] - mean) / std_dev;
        }

        // Calculate filtered mean
        float event_mean = calculate_mean_of_filtered_segment(buffer, len);

        // Quantize to bucket
        output_buckets[i] = dynamic_quantize(event_mean, fine_min, fine_max, fine_range, n_buckets);
    }

    free(buffer);
}

// Copy of dynamic_quantize from src/rsketch.c:18-53
uint32_t dynamic_quantize(float signal,
                          float fine_min,
                          float fine_max,
                          float fine_range,
                          uint32_t n_buckets)
{
    // Total range for normalization
    float minVal = -3.0, maxVal = 3.0;
    float range = maxVal - minVal;
    float coarse_coef1 = (1-fine_range)/2;
    float coarse_coef2 = fine_range + coarse_coef1;

    // Normalize the signal to [0, 1]
    float normalized = (signal - minVal) / range;

    float a = (fine_min - minVal) / range;
    float b = (fine_max - minVal) / range;

    // Conditional quantization based on the segment
    float quantized = fine_max;
    if (signal >= fine_min && signal <= fine_max) {
        // Within [fine_min, fine_max], map to a sub-range [a, b] in [0, 1],
        // then scale to [0, fine_range] for finer granularity
        quantized = fine_range * ((normalized - a) / (b - a));
    }
    else {
        // Outside [fine_min, fine_max], split the rest of [0, 1] into two and map accordingly
        if (normalized < 0.5) quantized = fine_range + coarse_coef1 * normalized; // Coarser granularity
        else quantized = coarse_coef2 + coarse_coef1 * normalized; // Coarser granularity
    }

    // Map the quantized value back to the range [0, 2^n_buckets - 1]
    uint32_t quantizedValue = (uint32_t)(quantized * (n_buckets-1));

    // Clamp to valid range (handle floating point edge cases)
    if (quantizedValue >= n_buckets) {
        quantizedValue = n_buckets - 1;
    }

    return quantizedValue;
}

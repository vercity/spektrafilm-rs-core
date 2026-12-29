// Rust serializes submission, statistics and eviction. Only programs survive a call.
// No Objective-C objects, pointers to input data or command buffers cross this boundary.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *programs;
static NSHashTable<id<MTLBuffer>> *resources;
static uint64_t builds, dispatches, peak;

void gilt_metal_clear(void) {
    @autoreleasepool {
        programs = nil;
        queue = nil;
        device = nil;
    }
}

void gilt_metal_stats(uint64_t *out) {
    @autoreleasepool {
        uint64_t live = 0;
        for (id<MTLBuffer> buffer in resources.allObjects) live += buffer.allocatedSize;
        out[0] = dispatches;
        out[1] = builds;
        out[2] = live;
        out[3] = peak;
        out[4] = device.currentAllocatedSize;
        out[5] = programs.count;
    }
}

static id<MTLComputePipelineState> program(NSString *name, NSString *source) {
    if (!queue) {
        device = MTLCreateSystemDefaultDevice();
        queue = [device newCommandQueue];
        if (!queue) return nil;
        programs = [NSMutableDictionary dictionary];
        if (!resources) resources = [NSHashTable weakObjectsHashTable];
    }
    if (programs[name]) return programs[name];
    MTLCompileOptions *options = [MTLCompileOptions new];
    options.languageVersion = MTLLanguageVersion2_4;
    if (@available(iOS 18, macOS 15, *)) options.mathMode = MTLMathModeSafe;
    else options.fastMathEnabled = NO;
    id<MTLLibrary> lib = [device newLibraryWithSource:source options:options error:NULL];
    id<MTLFunction> kernel = [lib newFunctionWithName:name];
    if (!kernel) return nil;
    id<MTLComputePipelineState> state = [device newComputePipelineStateWithFunction:kernel error:NULL];
    if (state) {
        programs[name] = state;
        builds++;
    }
    return state;
}

bool gilt_metal_run(const char *name, const char *source, size_t count,
                    size_t n, const void *const *inputs, const size_t *sizes,
                    void *result, size_t length) {
    @autoreleasepool {
        @try {
            id<MTLComputePipelineState> state = program(@(name), @(source));
            if (!state) return false;
            // Hold everything explicitly until waitUntilCompleted, even on command error.
            __attribute__((objc_precise_lifetime)) NSMutableArray *buffers = [NSMutableArray array];
            size_t bytes = 0;
            for (size_t i = 0; i <= n; ++i) {
                id<MTLBuffer> b = i == n
                    ? [device newBufferWithLength:length options:MTLResourceStorageModeShared]
                    : [device newBufferWithBytes:inputs[i] length:sizes[i] options:MTLResourceStorageModeShared];
                if (!b) return false;
                bytes += b.allocatedSize;
                [resources addObject:b];
                [buffers addObject:b];
            }
            peak = MAX(peak, bytes);
            id<MTLCommandBuffer> job = [queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> encoder = [job computeCommandEncoder];
            if (!encoder) return false;
            [encoder setComputePipelineState:state];
            for (size_t i = 0; i <= n; ++i) [encoder setBuffer:buffers[i] offset:0 atIndex:i];
            NSUInteger width = MIN(128, state.maxTotalThreadsPerThreadgroup);
            [encoder dispatchThreadgroups:MTLSizeMake((count+width-1)/width, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
            [encoder endEncoding];
            [job commit];
            [job waitUntilCompleted];
            if (job.status != MTLCommandBufferStatusCompleted) return false;
            dispatches++;
            memcpy(result, [buffers[n] contents], length);
            return true;
        } @catch (NSException *e) {
            return false;
        }
    }
}

// Use Darwin's public VM interface for large transient CPU proof buffers.
// These allocations never enter libmalloc's reusable large-block cache.
#include <sys/mman.h>
void *gilt_trial_map(size_t length) {
    void *p = mmap(NULL, length, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    return p == MAP_FAILED ? NULL : p;
}
void gilt_trial_unmap(void *p, size_t length) {
    munmap(p, length);
}

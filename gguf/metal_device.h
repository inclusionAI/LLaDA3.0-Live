// Scoped to the pinned ggml-metal device translation unit (manual reference counting).
#import <Metal/Metal.h>

static inline id<MTLDevice> live_default_device(void) {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (device == nil) {
        NSArray<id<MTLDevice>> * devices = MTLCopyAllDevices();
        device = [[devices firstObject] retain];
        [devices release];
    }
    return device;
}
#define MTLCreateSystemDefaultDevice() live_default_device()

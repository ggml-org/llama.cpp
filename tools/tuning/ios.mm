#import <UIKit/UIKit.h>

#include "ggml.h"

#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <string>
#include <unistd.h>
#include <vector>

int metal_tuning_main(int argc, char ** argv);

static int redirect_stream(FILE * stream, NSURL * file) {
    const int target = fileno(stream);
    int saved = dup(target);
    if (saved < 0) {
        return -1;
    }
    int fd = open(file.fileSystemRepresentation, O_WRONLY | O_CREAT | O_EXCL, 0600);
    if (fd < 0 || fflush(stream) != 0 || dup2(fd, target) < 0) {
        close(saved);
        saved = -1;
    }
    if (fd >= 0) {
        close(fd);
    }
    return saved;
}

static bool restore_stream(FILE * stream, int saved) {
    if (saved < 0) {
        return false;
    }
    bool ok = fflush(stream) == 0 && !ferror(stream);
    int rc = dup2(saved, fileno(stream));
    close(saved);
    return ok && rc >= 0;
}

static NSArray<NSString *> * tuner_arguments(NSArray<NSString *> * args) {
    // Skip only known Xcode settings so the CLI can report misspelled options.
    NSArray<NSString *> * settings = @[
        @"-AppleLanguages",
        @"-AppleLocale",
        @"-NSDocumentRevisionsDebugMode",
        @"-com.apple.CoreData.SQLDebug",
    ];

    NSUInteger first = 1;
    while (first + 1 < args.count && [settings containsObject:args[first]] && ![args[first + 1] hasPrefix:@"-"]) {
        first += 2;
    }
    if (first < args.count && [args[first] isEqualToString:@"--"]) {
        ++first;
    }
    return first < args.count ? [args subarrayWithRange:NSMakeRange(first, args.count - first)] : @[];
}

static int run_tuner(NSArray<NSString *> * args, NSURL * dir) {
    std::vector<std::string> argv_s = { "ggml-metal-tuning" };
    for (NSString * arg in args) {
        argv_s.emplace_back(arg.UTF8String);
    }
    std::vector<char *> argv;
    for (auto & arg : argv_s) {
        argv.push_back(arg.data());
    }
    argv.push_back(nullptr);

    // Keep the CLI's two streams separate. The sweep log includes Metal's device initialization.
    int out = redirect_stream(stdout, [dir URLByAppendingPathComponent:@"rows.txt"]);
    int err = redirect_stream(stderr, [dir URLByAppendingPathComponent:@"sweep.log"]);
    int rc = out >= 0 && err >= 0 ? metal_tuning_main((int) argv_s.size(), argv.data()) : EXIT_FAILURE;
    bool out_ok = restore_stream(stdout, out);
    bool err_ok = restore_stream(stderr, err);
    return out_ok && err_ok ? rc : EXIT_FAILURE;
}

@interface TuningApp : UIResponder <UIApplicationDelegate>
@end

@implementation TuningApp
@end

@interface TuningScene : UIResponder <UIWindowSceneDelegate>
@property(nonatomic, strong) UIWindow * window;
@property(nonatomic, strong) UILabel  * label;
@property(nonatomic) BOOL started;
@property(nonatomic) BOOL interrupted;
@end

@implementation TuningScene
- (void)scene:(UIScene *)scene willConnectToSession:(UISceneSession *)session options:(UISceneConnectionOptions *)options {
    (void) session;
    (void) options;
    self.window = [[UIWindow alloc] initWithWindowScene:(UIWindowScene *)scene];
    self.label = [UILabel new];
    self.label.text = @"ggml-metal-tuning\n\nPass a tuner name as a launch argument. Use --help to list tuners in rows.txt.";
    self.label.numberOfLines = 0;
    self.label.font = [UIFont preferredFontForTextStyle:UIFontTextStyleBody];
    self.label.adjustsFontForContentSizeCategory = YES;
    self.label.textAlignment = NSTextAlignmentCenter;
    self.label.backgroundColor = UIColor.systemBackgroundColor;
    self.window.rootViewController = [UIViewController new];
    self.window.rootViewController.view = self.label;
    [self.window makeKeyAndVisible];
}

- (void)sceneWillResignActive:(UIScene *)scene {
    (void) scene;

    // Discard interrupted measurements even when the tuner returns zero.
    if (self.started) {
        self.interrupted = YES;
    }
}

- (void)sceneDidBecomeActive:(UIScene *)scene {
    (void) scene;
    if (self.started) {
        return;
    }

    NSProcessInfo * info = NSProcessInfo.processInfo;
    NSString * run = info.environment[@"GGML_TUNING_RUN"];
    NSArray<NSString *> * args = tuner_arguments(info.arguments);
    if (args.count == 0) {
        if (run) {
            exit(EXIT_FAILURE);
        }
        return;
    }

    self.started = YES;

    NSUUID * uuid = run ? [[NSUUID alloc] initWithUUIDString:run] : NSUUID.UUID;
    NSFileManager * files = NSFileManager.defaultManager;
    NSURL * docs = [files URLsForDirectory:NSDocumentDirectory inDomains:NSUserDomainMask].firstObject;
    NSURL * dir = uuid ? [files.temporaryDirectory URLByAppendingPathComponent:uuid.UUIDString] : nil;
    NSURL * output = uuid ? [docs URLByAppendingPathComponent:uuid.UUIDString] : nil;
    if (!dir || !output || [files fileExistsAtPath:output.path] ||
            ![files createDirectoryAtURL:dir withIntermediateDirectories:NO attributes:nil error:nil]) {
        self.label.text = @"Cannot create the output directory.";
        if (run) {
            exit(EXIT_FAILURE);
        }
        return;
    }

    BOOL idle_timer_disabled = UIApplication.sharedApplication.idleTimerDisabled;
    UIApplication.sharedApplication.idleTimerDisabled = YES;
    self.label.text = [NSString stringWithFormat:@"%@\n\nKeep this app in the foreground.", [args componentsJoinedByString:@" "]];
    NSTimeInterval start = info.systemUptime;
    NSThread * worker = [[NSThread alloc] initWithBlock:^{
        @autoreleasepool {
            int rc = run_tuner(args, dir);
            dispatch_async(dispatch_get_main_queue(), ^{
                UIApplication.sharedApplication.idleTimerDisabled = idle_timer_disabled;
                NSMutableDictionary * sizes = [NSMutableDictionary dictionary];
                for (NSString * name in @[@"sweep.log", @"rows.txt"]) {
                    NSString * path = [dir URLByAppendingPathComponent:name].path;
                    sizes[name] = [files attributesOfItemAtPath:path error:nil][NSFileSize];
                }
                NSDictionary * result = @{
                    @"run": uuid.UUIDString, @"args": args, @"exit": @(rc), @"interrupted": @(self.interrupted),
                    @"commit": @(ggml_commit()), @"os": info.operatingSystemVersionString,
                    @"seconds": @(info.systemUptime - start), @"sizes": sizes
                };
                NSData * data = [NSJSONSerialization dataWithJSONObject:result options:0 error:nil];

                // Keep incomplete runs out of Documents if either file size is unavailable.
                BOOL saved = sizes.count == 2 &&
                             [data writeToURL:[dir URLByAppendingPathComponent:@"result.json"] atomically:YES] &&
                             [files moveItemAtURL:dir toURL:output error:nil];
                BOOL ok = saved && !self.interrupted && rc == 0;
                if (run) {
                    // End the console session so the host can copy this shard.
                    exit(ok ? EXIT_SUCCESS : EXIT_FAILURE);
                }
                NSString * status = ok ? @"Finished." : @"Sweep failed or interrupted. Discard this run.";
                self.label.text = saved ? [NSString stringWithFormat:@"%@ See Files > ggml-metal-tuning\n%@", status, uuid.UUIDString]
                                        : @"Cannot save the results.";
            });
        }
    }];
    worker.stackSize = 8u << 20;
    [worker start];
}
@end

int main(int argc, char ** argv) {
    @autoreleasepool {
        return UIApplicationMain(argc, argv, nil, NSStringFromClass(TuningApp.class));
    }
}

const std = @import("std");

/// Supported LLM providers
pub const Kind = enum {
    openai,
    anthropic,
    dashscope,
    ollama,
    custom,

    pub fn defaultBaseUrl(self: Kind) []const u8 {
        return switch (self) {
            .openai => "https://api.openai.com/v1/chat/completions",
            .anthropic => "https://api.anthropic.com/v1/messages",
            .dashscope => "https://coding-intl.dashscope.aliyuncs.com/v1/chat/completions",
            .ollama => "http://localhost:11434/v1/chat/completions",
            .custom => "",
        };
    }

    /// Whether this provider uses OpenAI-compatible API format
    pub fn isOpenAICompatible(self: Kind) bool {
        return switch (self) {
            .openai, .dashscope, .ollama, .custom => true,
            .anthropic => false,
        };
    }

    pub fn authHeaderName(self: Kind) []const u8 {
        return switch (self) {
            .anthropic => "x-api-key",
            else => "Authorization",
        };
    }

    pub fn formatAuthValue(self: Kind, allocator: std.mem.Allocator, api_key: []const u8) ![]const u8 {
        return switch (self) {
            .anthropic => try allocator.dupe(u8, api_key),
            else => try std.fmt.allocPrint(allocator, "Bearer {s}", .{api_key}),
        };
    }
};

/// Provider configuration
pub const Config = struct {
    kind: Kind,
    api_key: []const u8,
    base_url: ?[]const u8 = null,
    model: []const u8,
    /// Extra headers (e.g., anthropic-version)
    extra_headers: []const Header = &.{},

    pub fn effectiveBaseUrl(self: *const Config) []const u8 {
        return self.base_url orelse self.kind.defaultBaseUrl();
    }

    pub const Header = struct {
        name: []const u8,
        value: []const u8,
    };
};

test "provider defaults" {
    const testing = std.testing;
    try testing.expect(Kind.openai.isOpenAICompatible());
    try testing.expect(Kind.dashscope.isOpenAICompatible());
    try testing.expect(!Kind.anthropic.isOpenAICompatible());
    try testing.expectEqualStrings("x-api-key", Kind.anthropic.authHeaderName());
    try testing.expectEqualStrings("Authorization", Kind.openai.authHeaderName());
}

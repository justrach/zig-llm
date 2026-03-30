const std = @import("std");
const Provider = @import("provider.zig");
const Message = @import("message.zig");
const Tool = @import("tool.zig");

/// Unified LLM request builder
pub const Request = struct {
    allocator: std.mem.Allocator,
    config: Provider.Config,
    messages: std.ArrayList(Message.Message),
    system_prompt: ?[]const u8 = null,
    tools: []const Tool.Definition = &.{},
    stream: bool = true,
    max_tokens: ?u32 = null,
    temperature: ?f32 = null,

    pub fn init(allocator: std.mem.Allocator, config: Provider.Config) Request {
        return .{
            .allocator = allocator,
            .config = config,
            .messages = .empty,
        };
    }

    pub fn deinit(self: *Request) void {
        self.messages.deinit(self.allocator);
    }

    pub fn setSystemPrompt(self: *Request, prompt: []const u8) void {
        self.system_prompt = prompt;
    }

    pub fn addMessage(self: *Request, msg: Message.Message) !void {
        try self.messages.append(self.allocator, msg);
    }

    pub fn addUserMessage(self: *Request, text: []const u8) !void {
        try self.addMessage(.{ .role = .user, .content = text });
    }

    pub fn addAssistantMessage(self: *Request, text: []const u8) !void {
        try self.addMessage(.{ .role = .assistant, .content = text });
    }

    pub fn setTools(self: *Request, defs: []const Tool.Definition) void {
        self.tools = defs;
    }

    /// Build the complete JSON request body
    pub fn buildBody(self: *const Request, allocator: std.mem.Allocator) ![]const u8 {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(allocator);

        const w = buf.writer(allocator);

        if (self.config.kind.isOpenAICompatible()) {
            try self.buildOpenAIBody(w);
        } else {
            try self.buildAnthropicBody(w);
        }

        return try allocator.dupe(u8, buf.items);
    }

    fn buildOpenAIBody(self: *const Request, w: anytype) !void {
        try w.writeAll("{\"model\":\"");
        try w.writeAll(self.config.model);
        try w.writeAll("\",\"stream\":");
        try w.writeAll(if (self.stream) "true" else "false");

        if (self.max_tokens) |mt| {
            try w.print(",\"max_tokens\":{d}", .{mt});
        }
        if (self.temperature) |temp| {
            try w.print(",\"temperature\":{d:.2}", .{temp});
        }

        try w.writeAll(",");
        try Message.writeOpenAIMessages(w, self.messages.items, self.system_prompt);

        if (self.tools.len > 0) {
            try Tool.writeOpenAITools(w, self.tools);
        }

        try w.writeAll("}");
    }

    fn buildAnthropicBody(self: *const Request, w: anytype) !void {
        try w.writeAll("{\"model\":\"");
        try w.writeAll(self.config.model);
        try w.writeAll("\",\"stream\":");
        try w.writeAll(if (self.stream) "true" else "false");

        if (self.max_tokens) |mt| {
            try w.print(",\"max_tokens\":{d}", .{mt});
        } else {
            try w.writeAll(",\"max_tokens\":4096");
        }
        if (self.temperature) |temp| {
            try w.print(",\"temperature\":{d:.2}", .{temp});
        }

        try w.writeAll(",");
        try Message.writeAnthropicMessages(w, self.messages.items, self.system_prompt);

        if (self.tools.len > 0) {
            try Tool.writeAnthropicTools(w, self.tools);
        }

        try w.writeAll("}");
    }

    /// Get HTTP headers for this request
    pub fn getHeaders(self: *const Request, allocator: std.mem.Allocator) !Headers {
        return .{
            .auth_name = self.config.kind.authHeaderName(),
            .auth_value = try self.config.kind.formatAuthValue(allocator, self.config.api_key),
            .content_type = "application/json",
            .provider_kind = self.config.kind,
            .allocator = allocator,
        };
    }

    pub const Headers = struct {
        auth_name: []const u8,
        auth_value: []const u8,
        content_type: []const u8,
        provider_kind: Provider.Kind,
        allocator: std.mem.Allocator,

        pub fn deinit(self: *Headers) void {
            self.allocator.free(self.auth_value);
        }
    };
};

test "openai request building" {
    const testing = std.testing;
    const config: Provider.Config = .{
        .kind = .openai,
        .api_key = "sk-test",
        .model = "gpt-4o",
    };

    var req = Request.init(testing.allocator, config);
    defer req.deinit();

    req.setSystemPrompt("You are helpful.");
    try req.addUserMessage("Hello!");
    req.setTools(&Tool.standard_tools);

    const body = try req.buildBody(testing.allocator);
    defer testing.allocator.free(body);

    try testing.expect(std.mem.indexOf(u8, body, "\"model\":\"gpt-4o\"") != null);
    try testing.expect(std.mem.indexOf(u8, body, "\"role\":\"system\"") != null);
    try testing.expect(std.mem.indexOf(u8, body, "\"role\":\"user\"") != null);
    try testing.expect(std.mem.indexOf(u8, body, "\"tools\":[") != null);
}

test "anthropic request building" {
    const testing = std.testing;
    const config: Provider.Config = .{
        .kind = .anthropic,
        .api_key = "sk-ant-test",
        .model = "claude-sonnet-4-20250514",
    };

    var req = Request.init(testing.allocator, config);
    defer req.deinit();

    req.setSystemPrompt("You are helpful.");
    try req.addUserMessage("Hello!");

    const body = try req.buildBody(testing.allocator);
    defer testing.allocator.free(body);

    try testing.expect(std.mem.indexOf(u8, body, "\"system\":\"You are helpful.\"") != null);
    try testing.expect(std.mem.indexOf(u8, body, "\"max_tokens\":4096") != null);
}

const std = @import("std");
const Provider = @import("provider.zig");
const Tool = @import("tool.zig");

/// Unified streaming event
pub const Event = union(enum) {
    /// Text content delta
    text_delta: []const u8,
    /// A tool call has been fully accumulated
    tool_call: Tool.Call,
    /// Stream finished normally
    done,
    /// Stream finished with tool calls pending
    tool_calls_pending: []Tool.Call,
    /// Error occurred
    err: []const u8,
};

/// Accumulates SSE chunks into unified events.
/// Works with both OpenAI and Anthropic streaming formats.
pub const Parser = struct {
    allocator: std.mem.Allocator,
    provider_kind: Provider.Kind,
    // Tool call accumulators (OpenAI streams tool calls incrementally)
    tool_ids: std.ArrayList(std.ArrayList(u8)),
    tool_names: std.ArrayList(std.ArrayList(u8)),
    tool_args: std.ArrayList(std.ArrayList(u8)),
    has_tool_calls: bool,
    finished: bool,

    pub fn init(allocator: std.mem.Allocator, provider_kind: Provider.Kind) Parser {
        return .{
            .allocator = allocator,
            .provider_kind = provider_kind,
            .tool_ids = .empty,
            .tool_names = .empty,
            .tool_args = .empty,
            .has_tool_calls = false,
            .finished = false,
        };
    }

    pub fn deinit(self: *Parser) void {
        for (self.tool_ids.items) |*item| item.deinit(self.allocator);
        self.tool_ids.deinit(self.allocator);
        for (self.tool_names.items) |*item| item.deinit(self.allocator);
        self.tool_names.deinit(self.allocator);
        for (self.tool_args.items) |*item| item.deinit(self.allocator);
        self.tool_args.deinit(self.allocator);
    }

    /// Parse a single SSE line and return an event if one was produced.
    /// Returns null if the line didn't produce an event (e.g., empty line, partial data).
    pub fn parseLine(self: *Parser, line: []const u8) ?Event {
        if (line.len == 0) return null;

        if (self.provider_kind.isOpenAICompatible()) {
            return self.parseOpenAILine(line);
        } else {
            return self.parseAnthropicLine(line);
        }
    }

    /// Signal end of stream - returns final event if tool calls were accumulated
    pub fn finish(self: *Parser) ?Event {
        if (self.has_tool_calls) {
            const calls = self.finalizeToolCalls() catch return null;
            if (calls.len > 0) {
                return .{ .tool_calls_pending = calls };
            }
        }
        return .done;
    }

    // ── OpenAI Format ───────────────────────────────────────────────────
    fn parseOpenAILine(self: *Parser, line: []const u8) ?Event {
        if (!std.mem.startsWith(u8, line, "data: ")) return null;
        const data = line[6..];
        if (std.mem.eql(u8, data, "[DONE]")) {
            self.finished = true;
            return self.finish();
        }

        const parsed = std.json.parseFromSlice(OpenAIChunk, self.allocator, data, .{
            .ignore_unknown_fields = true,
        }) catch return null;
        defer parsed.deinit();

        const chunk = parsed.value;
        if (chunk.choices.len == 0) return null;
        const choice = chunk.choices[0];
        const delta = choice.delta;

        // Check finish reason
        if (choice.finish_reason) |reason| {
            if (std.mem.eql(u8, reason, "tool_calls")) {
                self.has_tool_calls = true;
            }
        }

        // Accumulate tool calls
        if (delta.tool_calls) |tc_deltas| {
            for (tc_deltas) |tc| {
                self.accumulateToolCall(tc) catch {};
            }
        }

        // Return text delta
        if (delta.content) |content| {
            if (content.len > 0) {
                const owned = self.allocator.dupe(u8, content) catch return null;
                return .{ .text_delta = owned };
            }
        }

        return null;
    }

    // ── Anthropic Format ────────────────────────────────────────────────
    fn parseAnthropicLine(self: *Parser, line: []const u8) ?Event {
        if (!std.mem.startsWith(u8, line, "data: ")) return null;
        const data = line[6..];

        const parsed = std.json.parseFromSlice(AnthropicEvent, self.allocator, data, .{
            .ignore_unknown_fields = true,
        }) catch return null;
        defer parsed.deinit();

        const event = parsed.value;

        if (std.mem.eql(u8, event.type, "content_block_delta")) {
            if (event.delta) |delta| {
                if (std.mem.eql(u8, delta.type, "text_delta")) {
                    if (delta.text) |txt| {
                        const owned = self.allocator.dupe(u8, txt) catch return null;
                        return .{ .text_delta = owned };
                    }
                } else if (std.mem.eql(u8, delta.type, "input_json_delta")) {
                    // Tool input streaming - accumulate
                    if (delta.partial_json) |pj| {
                        if (self.tool_args.items.len > 0) {
                            const last = &self.tool_args.items[self.tool_args.items.len - 1];
                            last.appendSlice(self.allocator, pj) catch {};
                        }
                    }
                }
            }
        } else if (std.mem.eql(u8, event.type, "content_block_start")) {
            if (event.content_block) |cb| {
                if (std.mem.eql(u8, cb.type, "tool_use")) {
                    self.has_tool_calls = true;
                    // Start a new tool call accumulator
                    var id_buf: std.ArrayList(u8) = .empty;
                    id_buf.appendSlice(self.allocator, cb.id orelse "") catch {};
                    self.tool_ids.append(self.allocator, id_buf) catch {};

                    var name_buf: std.ArrayList(u8) = .empty;
                    name_buf.appendSlice(self.allocator, cb.name orelse "") catch {};
                    self.tool_names.append(self.allocator, name_buf) catch {};

                    self.tool_args.append(self.allocator, .empty) catch {};
                }
            }
        } else if (std.mem.eql(u8, event.type, "message_stop")) {
            self.finished = true;
            return self.finish();
        }

        return null;
    }

    // ── Tool Call Accumulation ───────────────────────────────────────────
    fn accumulateToolCall(self: *Parser, tc: OpenAIChunk.DeltaToolCall) !void {
        const idx: usize = tc.index;

        // Grow accumulators if needed
        while (self.tool_ids.items.len <= idx) {
            try self.tool_ids.append(self.allocator, .empty);
            try self.tool_names.append(self.allocator, .empty);
            try self.tool_args.append(self.allocator, .empty);
        }

        if (tc.id) |id| {
            try self.tool_ids.items[idx].appendSlice(self.allocator, id);
        }
        if (tc.function) |func| {
            if (func.name) |name| {
                try self.tool_names.items[idx].appendSlice(self.allocator, name);
            }
            if (func.arguments) |args| {
                try self.tool_args.items[idx].appendSlice(self.allocator, args);
            }
        }
    }

    fn finalizeToolCalls(self: *Parser) ![]Tool.Call {
        const count = self.tool_ids.items.len;
        if (count == 0) return &.{};

        const result = try self.allocator.alloc(Tool.Call, count);
        for (0..count) |i| {
            result[i] = .{
                .id = try self.allocator.dupe(u8, self.tool_ids.items[i].items),
                .name = try self.allocator.dupe(u8, self.tool_names.items[i].items),
                .arguments_json = try self.allocator.dupe(u8, self.tool_args.items[i].items),
            };
        }
        return result;
    }
};

// ── JSON Types ──────────────────────────────────────────────────────────────
const OpenAIChunk = struct {
    choices: []const Choice = &.{},

    const Choice = struct {
        delta: Delta = .{},
        finish_reason: ?[]const u8 = null,
    };

    const Delta = struct {
        role: ?[]const u8 = null,
        content: ?[]const u8 = null,
        reasoning_content: ?[]const u8 = null,
        tool_calls: ?[]const DeltaToolCall = null,
    };

    const DeltaToolCall = struct {
        index: u32 = 0,
        id: ?[]const u8 = null,
        function: ?DeltaFunction = null,
    };

    const DeltaFunction = struct {
        name: ?[]const u8 = null,
        arguments: ?[]const u8 = null,
    };
};

const AnthropicEvent = struct {
    type: []const u8 = "",
    delta: ?AnthropicDelta = null,
    content_block: ?ContentBlock = null,

    const AnthropicDelta = struct {
        type: []const u8 = "",
        text: ?[]const u8 = null,
        partial_json: ?[]const u8 = null,
    };

    const ContentBlock = struct {
        type: []const u8 = "",
        id: ?[]const u8 = null,
        name: ?[]const u8 = null,
    };
};

test "openai stream parsing" {
    const testing = std.testing;
    var parser = Parser.init(testing.allocator, .openai);
    defer parser.deinit();

    // Test text delta
    const line = "data: {\"choices\":[{\"delta\":{\"content\":\"Hello\"}}]}";
    const event = parser.parseLine(line);
    try testing.expect(event != null);
    switch (event.?) {
        .text_delta => |txt| {
            try testing.expectEqualStrings("Hello", txt);
            testing.allocator.free(txt);
        },
        else => try testing.expect(false),
    }

    // Test DONE
    const done = parser.parseLine("data: [DONE]");
    try testing.expect(done != null);
    switch (done.?) {
        .done => {},
        else => try testing.expect(false),
    }
}

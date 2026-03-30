const std = @import("std");

/// Unified message role
pub const Role = enum {
    system,
    user,
    assistant,
    tool,

    pub fn toOpenAI(self: Role) []const u8 {
        return switch (self) {
            .system => "system",
            .user => "user",
            .assistant => "assistant",
            .tool => "tool",
        };
    }

    pub fn toAnthropic(self: Role) []const u8 {
        return switch (self) {
            .user, .system, .tool => "user",
            .assistant => "assistant",
        };
    }
};

/// Unified message type - simple and flat to avoid allocation issues
pub const Message = struct {
    role: Role,
    /// Text content (null for assistant tool-call-only messages)
    content: ?[]const u8 = null,
    /// For tool result messages
    tool_call_id: ?[]const u8 = null,
    /// Tool name (for tool result messages)
    name: ?[]const u8 = null,
    /// Raw tool_calls JSON (for assistant messages that invoked tools, OpenAI format)
    tool_calls_json: ?[]const u8 = null,
    /// For Anthropic tool_use blocks: raw input JSON
    tool_use_id: ?[]const u8 = null,
    tool_use_input_json: ?[]const u8 = null,
};

/// Serialize messages to OpenAI JSON format
pub fn writeOpenAIMessages(writer: anytype, messages: []const Message, system_prompt: ?[]const u8) !void {
    try writer.writeAll("\"messages\":[");

    var first = true;

    if (system_prompt) |sys| {
        try writer.writeAll("{\"role\":\"system\",\"content\":\"");
        try writeJsonEscaped(writer, sys);
        try writer.writeAll("\"}");
        first = false;
    }

    for (messages) |msg| {
        if (msg.role == .system) continue;
        if (!first) try writer.writeAll(",");
        first = false;

        try writer.writeAll("{\"role\":\"");
        try writer.writeAll(msg.role.toOpenAI());
        try writer.writeAll("\"");

        if (msg.content) |content| {
            try writer.writeAll(",\"content\":\"");
            try writeJsonEscaped(writer, content);
            try writer.writeAll("\"");
        } else {
            try writer.writeAll(",\"content\":null");
        }

        if (msg.tool_call_id) |tcid| {
            try writer.writeAll(",\"tool_call_id\":\"");
            try writeJsonEscaped(writer, tcid);
            try writer.writeAll("\"");
        }

        if (msg.name) |n| {
            try writer.writeAll(",\"name\":\"");
            try writeJsonEscaped(writer, n);
            try writer.writeAll("\"");
        }

        if (msg.tool_calls_json) |tc| {
            try writer.writeAll(",\"tool_calls\":");
            try writer.writeAll(tc);
        }

        try writer.writeAll("}");
    }

    try writer.writeAll("]");
}

/// Serialize messages to Anthropic JSON format
pub fn writeAnthropicMessages(writer: anytype, messages: []const Message, system_prompt: ?[]const u8) !void {
    if (system_prompt) |sys| {
        try writer.writeAll("\"system\":\"");
        try writeJsonEscaped(writer, sys);
        try writer.writeAll("\",");
    }

    try writer.writeAll("\"messages\":[");

    var first = true;
    for (messages) |msg| {
        if (msg.role == .system) continue;
        if (!first) try writer.writeAll(",");
        first = false;

        try writer.writeAll("{\"role\":\"");
        try writer.writeAll(msg.role.toAnthropic());
        try writer.writeAll("\",\"content\":[");

        if (msg.role == .tool and msg.tool_call_id != null) {
            // Tool result block
            try writer.writeAll("{\"type\":\"tool_result\",\"tool_use_id\":\"");
            try writeJsonEscaped(writer, msg.tool_call_id.?);
            try writer.writeAll("\",\"content\":\"");
            try writeJsonEscaped(writer, msg.content orelse "");
            try writer.writeAll("\"}");
        } else if (msg.tool_use_id != null) {
            // Tool use block (assistant requesting tool)
            try writer.writeAll("{\"type\":\"tool_use\",\"id\":\"");
            try writeJsonEscaped(writer, msg.tool_use_id.?);
            try writer.writeAll("\",\"name\":\"");
            try writeJsonEscaped(writer, msg.name orelse "");
            try writer.writeAll("\",\"input\":");
            try writer.writeAll(msg.tool_use_input_json orelse "{}");
            try writer.writeAll("}");
        } else {
            // Text block
            try writer.writeAll("{\"type\":\"text\",\"text\":\"");
            try writeJsonEscaped(writer, msg.content orelse "");
            try writer.writeAll("\"}");
        }

        try writer.writeAll("]}");
    }

    try writer.writeAll("]");
}

pub fn writeJsonEscaped(writer: anytype, str: []const u8) !void {
    for (str) |c| {
        switch (c) {
            '"' => try writer.writeAll("\\\""),
            '\\' => try writer.writeAll("\\\\"),
            '\n' => try writer.writeAll("\\n"),
            '\r' => try writer.writeAll("\\r"),
            '\t' => try writer.writeAll("\\t"),
            else => {
                if (c < 0x20) {
                    try writer.print("\\u{x:0>4}", .{c});
                } else {
                    try writer.writeAll(&.{c});
                }
            },
        }
    }
}

test "openai message serialization" {
    const testing = std.testing;
    var buf: [4096]u8 = undefined;
    var fbs = std.io.fixedBufferStream(&buf);
    const writer = fbs.writer();

    const msgs = [_]Message{
        .{ .role = .user, .content = "Hello!" },
    };

    try writeOpenAIMessages(writer, &msgs, "You are helpful.");
    const result = fbs.getWritten();
    try testing.expect(std.mem.indexOf(u8, result, "\"role\":\"system\"") != null);
    try testing.expect(std.mem.indexOf(u8, result, "\"role\":\"user\"") != null);
    try testing.expect(std.mem.indexOf(u8, result, "Hello!") != null);
}

test "anthropic message serialization" {
    const testing = std.testing;
    var buf: [4096]u8 = undefined;
    var fbs = std.io.fixedBufferStream(&buf);
    const writer = fbs.writer();

    const msgs = [_]Message{
        .{ .role = .user, .content = "Hello!" },
    };

    try writeAnthropicMessages(writer, &msgs, "You are helpful.");
    const result = fbs.getWritten();
    // System is top-level in Anthropic
    try testing.expect(std.mem.indexOf(u8, result, "\"system\":\"You are helpful.\"") != null);
    try testing.expect(std.mem.indexOf(u8, result, "\"type\":\"text\"") != null);
}

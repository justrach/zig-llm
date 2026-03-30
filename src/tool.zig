const std = @import("std");
const message = @import("message.zig");

/// Unified tool definition
pub const Definition = struct {
    name: []const u8,
    description: []const u8,
    /// JSON Schema for parameters
    parameters_json: []const u8,
};

/// Unified tool call (parsed from either provider's format)
pub const Call = struct {
    id: []const u8,
    name: []const u8,
    arguments_json: []const u8,

    pub fn deinit(self: *const Call, allocator: std.mem.Allocator) void {
        allocator.free(self.id);
        allocator.free(self.name);
        allocator.free(self.arguments_json);
    }
};

/// Write tool definitions in OpenAI format
pub fn writeOpenAITools(writer: anytype, defs: []const Definition) !void {
    try writer.writeAll(",\"tools\":[");
    for (defs, 0..) |def, i| {
        if (i > 0) try writer.writeAll(",");
        try writer.writeAll("{\"type\":\"function\",\"function\":{\"name\":\"");
        try writer.writeAll(def.name);
        try writer.writeAll("\",\"description\":\"");
        try message.writeJsonEscaped(writer, def.description);
        try writer.writeAll("\",\"parameters\":");
        try writer.writeAll(def.parameters_json);
        try writer.writeAll("}}");
    }
    try writer.writeAll("]");
}

/// Write tool definitions in Anthropic format
pub fn writeAnthropicTools(writer: anytype, defs: []const Definition) !void {
    try writer.writeAll(",\"tools\":[");
    for (defs, 0..) |def, i| {
        if (i > 0) try writer.writeAll(",");
        try writer.writeAll("{\"name\":\"");
        try writer.writeAll(def.name);
        try writer.writeAll("\",\"description\":\"");
        try message.writeJsonEscaped(writer, def.description);
        try writer.writeAll("\",\"input_schema\":");
        try writer.writeAll(def.parameters_json);
        try writer.writeAll("}");
    }
    try writer.writeAll("]");
}

// ── Common tool definitions ─────────────────────────────────────────────────
pub const bash = Definition{
    .name = "bash",
    .description = "Execute a shell command and return stdout/stderr.",
    .parameters_json = "{\"type\":\"object\",\"properties\":{\"command\":{\"type\":\"string\",\"description\":\"The shell command to execute\"}},\"required\":[\"command\"]}",
};

pub const read_file = Definition{
    .name = "read_file",
    .description = "Read the contents of a file at the given path.",
    .parameters_json = "{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\",\"description\":\"File path to read\"}},\"required\":[\"path\"]}",
};

pub const write_file = Definition{
    .name = "write_file",
    .description = "Write content to a file, creating it if needed or overwriting if it exists.",
    .parameters_json = "{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\",\"description\":\"File path to write to\"},\"content\":{\"type\":\"string\",\"description\":\"Content to write\"}},\"required\":[\"path\",\"content\"]}",
};

pub const list_directory = Definition{
    .name = "list_directory",
    .description = "List files and directories at the given path.",
    .parameters_json = "{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\",\"description\":\"Directory path to list (defaults to current directory)\"}},\"required\":[]}",
};

/// All standard coding tools
pub const standard_tools = [_]Definition{ bash, read_file, write_file, list_directory };

test "openai tool serialization" {
    const testing = std.testing;
    var buf: [4096]u8 = undefined;
    var fbs = std.io.fixedBufferStream(&buf);
    const writer = fbs.writer();

    try writeOpenAITools(writer, &.{bash});
    const result = fbs.getWritten();
    try testing.expect(std.mem.indexOf(u8, result, "\"type\":\"function\"") != null);
    try testing.expect(std.mem.indexOf(u8, result, "\"name\":\"bash\"") != null);
}

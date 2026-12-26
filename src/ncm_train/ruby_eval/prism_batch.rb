# Long-lived Prism parser for ncm_train.ruby_eval.syntax.
# Protocol: one JSON array of source strings per input line; one JSON array of results per output
# line, in order: {"bytes": source byte size, "errors": [[type, level, start_offset, end_offset, message]]}
# (offsets in bytes). Nothing is evaluated: Prism only parses.
require "json"
require "prism"

$stdout.sync = true
$stdout.binmode

$stdin.each_line do |line|
  sources = JSON.parse(line)
  results = sources.map do |source|
    source = source.scrub("?") # invalid UTF-8 (the Python side already sends valid text)
    errors = Prism.parse(source).errors.map do |error|
      location = error.location
      [error.type.to_s, error.level.to_s, location.start_offset, location.end_offset, error.message.scrub]
    end
    { "bytes" => source.bytesize, "errors" => errors }
  end
  $stdout.write(JSON.generate(results), "\n")
end

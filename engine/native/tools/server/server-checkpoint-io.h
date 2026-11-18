#pragma once

#include "common.h"

#include <cstdint>
#include <list>
#include <memory>
#include <string>

struct server_checkpoint_io_result {
    bool ok = false;
    std::string error;
    uint64_t bytes = 0;
    uint32_t count = 0;

    explicit operator bool() const { return ok; }
};

// Atomic, checksummed persistence for Rupayan context-checkpoint sidecars.
// Loading remains compatible with the original unchecksummed v1 format.
server_checkpoint_io_result server_checkpoints_estimate_size(
        const std::list<common_prompt_checkpoint> & checkpoints);

server_checkpoint_io_result server_checkpoints_save_file(
        const std::string & filepath,
        const std::list<common_prompt_checkpoint> & checkpoints);

server_checkpoint_io_result server_checkpoints_load_file(
        const std::string & filepath,
        std::list<common_prompt_checkpoint> & checkpoints);

// The same three calls for upstream's slot checkpoint list, whose entries are shared pointers.
server_checkpoint_io_result server_checkpoints_estimate_size(
        const std::list<std::shared_ptr<const common_prompt_checkpoint>> & checkpoints);

server_checkpoint_io_result server_checkpoints_save_file(
        const std::string & filepath,
        const std::list<std::shared_ptr<const common_prompt_checkpoint>> & checkpoints);

server_checkpoint_io_result server_checkpoints_load_file(
        const std::string & filepath,
        std::list<std::shared_ptr<const common_prompt_checkpoint>> & checkpoints);

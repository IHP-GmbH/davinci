/*
 * Davinci
 * Copyright (C) 2026  Davinci Authors
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */

#pragma once
#include <cstdint>
#include "common/types.hpp"

namespace davinci::io::parsers {
    enum class GdsRecord : uint8_t {
        HEADER=0x00, BGNLIB=0x01, LIBNAME=0x02, UNITS=0x03, ENDLIB=0x04,
        BGNSTR=0x05, STRNAME=0x06, ENDSTR=0x07, BOUNDARY=0x08, PATH=0x09,
        SREF=0x0A, AREF=0x0B, TEXT=0x0C, LAYER=0x0D, DATATYPE=0x0E,
        WIDTH=0x0F, XY=0x10, ENDEL=0x11, SNAME=0x12, COLROW=0x13,
        TEXTNODE=0x14, NODE=0x15, TEXTTYPE=0x16, PRESENTATION=0x17,
        STRING=0x19, STRANS=0x1A, MAG=0x1B, ANGLE=0x1C, UINTEGER=0x1D, 
        USTRING=0x1E, REFLIBS=0x1F, FONTS=0x20, PATHTYPE=0x21, GENERATIONS=0x22, 
        ATTRTABLE=0x23, STYPTABLE=0x24, STRTYPE=0x25, ELFLAGS=0x26, ELKEY=0x27, 
        LINKTYPE=0x28, LINKKEYS=0x29, NODETYPE=0x2A, PROPATTR=0x2B, PROPVALUE=0x2C,
        BOX=0x2D, BOXTYPE=0x2E, PLEX=0x2F, BGNEXTN=0x30, ENDEXTN=0x31
    };

    class GdsParser {
    public:
        // Reads record header: length (2 bytes), type (1 byte), data type (1 byte)
        static bool read_record_header(const uint8_t*& ptr, const uint8_t* end, 
                                       uint32_t& out_len, GdsRecord& out_type);

        // Converts GDSII 8-byte real format to double
        static double gds_real_to_double(uint64_t real);

        // Fast update of BBox from raw big-endian XY data
        static void update_bbox_fast(const uint8_t* data, uint32_t length, common::BBox& bbox);

        // BBox update with margin (for Paths with Width/Extension)
        static void update_bbox_with_margin(const uint8_t* data, uint32_t length, 
                                            int64_t margin, common::BBox& bbox);

        static inline uint16_t read_be16(const uint8_t* ptr) {
            return (uint16_t)((ptr[0] << 8) | ptr[1]);
        }
        
        static inline int32_t read_be32(const uint8_t* ptr) {
            return (int32_t)((uint32_t)ptr[0] << 24 | (uint32_t)ptr[1] << 16 | (uint32_t)ptr[2] << 8 | ptr[3]);
        }
    };
}
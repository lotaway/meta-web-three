package com.metawebthree.logistics.application.dto;

import java.util.List;

public record LogisticsOrderPageDTO(List<LogisticsOrderDTO> records, long total) {
}

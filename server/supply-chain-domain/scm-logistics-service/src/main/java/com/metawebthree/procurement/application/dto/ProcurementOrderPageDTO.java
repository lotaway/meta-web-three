package com.metawebthree.procurement.application.dto;

import java.util.List;

public record ProcurementOrderPageDTO(List<ProcurementOrderDTO> records, long total) {
}

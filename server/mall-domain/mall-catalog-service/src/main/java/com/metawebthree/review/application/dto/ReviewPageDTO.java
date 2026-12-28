package com.metawebthree.review.application.dto;

import java.util.List;

public record ReviewPageDTO(List<ReviewDTO> records, long total) {
}

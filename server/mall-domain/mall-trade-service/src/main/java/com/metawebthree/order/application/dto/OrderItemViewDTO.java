package com.metawebthree.order.application.dto;

import java.math.BigDecimal;
import lombok.Data;

@Data
public class OrderItemViewDTO {
    private Long id;
    private Long productId;
    private String productName;
    private String productPic;
    private BigDecimal productPrice;
    private Integer productQuantity;
}

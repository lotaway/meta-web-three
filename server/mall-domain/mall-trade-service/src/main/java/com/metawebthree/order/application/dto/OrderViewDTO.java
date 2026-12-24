package com.metawebthree.order.application.dto;

import java.math.BigDecimal;
import java.time.LocalDateTime;
import java.util.List;
import lombok.Data;

@Data
public class OrderViewDTO {
    private Long id;
    private String orderSn;
    private int status;
    private String orderStatus;
    private LocalDateTime createTime;
    private LocalDateTime paymentTime;
    private Integer payType;
    private String note;
    private BigDecimal totalAmount;
    private BigDecimal freightAmount;
    private BigDecimal couponAmount;
    private BigDecimal payAmount;
    private String receiverName;
    private String receiverPhone;
    private String receiverProvince;
    private String receiverCity;
    private String receiverRegion;
    private String receiverDetailAddress;
    private List<OrderItemViewDTO> orderItems;
}

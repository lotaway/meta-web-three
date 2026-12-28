package com.metawebthree.event.domain;

import com.metawebthree.event.BaseEvent;
import lombok.AllArgsConstructor;
import lombok.Data;
import lombok.EqualsAndHashCode;
import lombok.NoArgsConstructor;
import lombok.experimental.SuperBuilder;

@Data
@EqualsAndHashCode(callSuper = true)
@NoArgsConstructor
@AllArgsConstructor
@SuperBuilder
public class DomOrderCreatedEvent extends BaseEvent {
    private Long domOrderId;
    private String domOrderNo;
    private String originalOrderNo;
    private String customerId;
    private String customerName;
    private java.math.BigDecimal totalAmount;
    private String currency;
    private Integer priority;
    private String sourcingStrategy;
    private String region;
}

package com.metawebthree.event.domain;

import com.metawebthree.event.BaseEvent;
import lombok.AllArgsConstructor;
import lombok.Data;
import lombok.EqualsAndHashCode;
import lombok.NoArgsConstructor;
import lombok.experimental.SuperBuilder;

import java.math.BigDecimal;

@Data
@EqualsAndHashCode(callSuper = true)
@NoArgsConstructor
@AllArgsConstructor
@SuperBuilder
public class LogisticsDeliveredEvent extends BaseEvent {
    private String trackingNo;
    private String orderNo;
    private Long carrierId;
    private String carrierName;
    private BigDecimal freight;
}

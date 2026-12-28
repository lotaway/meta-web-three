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
public class DomOrderFulfilledEvent extends BaseEvent {
    private Long domOrderId;
    private String domOrderNo;
    private Long fulfillmentPlanId;
    private Integer totalLines;
    private Integer fulfilledLines;
    private Integer partiallyFulfilledLines;
    private Integer unfulfilledLines;
    private String status;
}

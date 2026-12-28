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
public class MesTaskCompletedEvent extends BaseEvent {
    private Long workOrderId;
    private String workOrderNo;
    private String productCode;
    private Long taskId;
    private String taskNo;
    private Integer qualifiedQuantity;
    private Integer defectiveQuantity;
}

package com.metawebthree.mes.infrastructure.persistence.dataobject;

import com.baomidou.mybatisplus.annotation.FieldFill;
import com.baomidou.mybatisplus.annotation.TableField;
import com.baomidou.mybatisplus.annotation.TableName;
import lombok.Data;
import lombok.AllArgsConstructor;
import lombok.EqualsAndHashCode;
import lombok.NoArgsConstructor;
import lombok.Builder;

import java.time.LocalDateTime;

/**
 * 工单 DO
 */
@Data

@AllArgsConstructor
@NoArgsConstructor
@Builder
@EqualsAndHashCode(callSuper = false)
@TableName("mes_work_order")
public class WorkOrderDO {
    
    private Long id;
    private String workOrderNo;
    private String productCode;
    private String productName;
    private Integer quantity;
    private Integer completedQuantity;
    private String status; // DRAFT, RELEASED, IN_PROGRESS, PAUSED, COMPLETED, CANCELLED
    private String statusCode; // 可配置状态机的状态码
    private String typeCode; // 工单类型: NORMAL, REWORK, REPAIR, SAMPLE
    private String priority; // LOW, NORMAL, HIGH, URGENT
    private String workshopId;
    private String processRouteId;
    private String processCode;
    private String processName;
    private Integer processStepNo;
    private Integer processStepCount;
    private Integer processRouteVersion;
    private Long processWorkstationId;
    private Integer processStandardTime;
    private String processQualityCheckpoint;
    private Integer processPredecessorStepNo;
    private Integer processSuccessorStepNo;
    private Long codeRuleId;
    private Long parentWorkOrderId; // 父工单ID
    private Long splitRuleId; // 拆分规则ID
    private Integer splitSequence; // 拆分序号
    private String splitType; // 拆分类型
    private Long bomId;
    private String bomVersion;
    private LocalDateTime bomEffectiveAt;
    private LocalDateTime plannedStartTime;
    private LocalDateTime plannedEndTime;
    private LocalDateTime actualStartTime;
    private LocalDateTime actualEndTime;
    @TableField(fill = FieldFill.INSERT)
    private LocalDateTime createdAt;
    @TableField(fill = FieldFill.INSERT_UPDATE)
    private LocalDateTime updatedAt;
}
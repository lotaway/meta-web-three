package com.metawebthree.mes.infrastructure.persistence.dataobject;

import com.baomidou.mybatisplus.annotation.IdType;
import com.baomidou.mybatisplus.annotation.TableId;
import com.baomidou.mybatisplus.annotation.TableName;
import lombok.Data;
import java.time.LocalDateTime;

@Data
@TableName("mes_scada_telemetry_failure")
public class ScadaTelemetryFailureDO {

    @TableId(type = IdType.ASSIGN_ID)
    private Long id;
    private String sourceName;
    private String topic;
    private String payload;
    private String pointPayload;
    private String failureStage;
    private String errorMessage;
    private String status;
    private LocalDateTime receivedAt;
    private LocalDateTime resolvedAt;
    private String resolvedBy;
    private String resolutionNote;
}

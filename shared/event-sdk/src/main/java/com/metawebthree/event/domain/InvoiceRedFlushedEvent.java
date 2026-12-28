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
public class InvoiceRedFlushedEvent extends BaseEvent {
    private String invoiceId;
    private String invoiceNo;
    private String reason;
}

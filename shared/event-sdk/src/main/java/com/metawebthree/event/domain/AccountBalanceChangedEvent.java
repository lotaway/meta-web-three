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
public class AccountBalanceChangedEvent extends BaseEvent {
    private Long accountId;
        private String accountNo;
        private java.math.BigDecimal beforeBalance;
        private java.math.BigDecimal afterBalance;
        private String changeType;
}

package com.metawebthree.wallet.domain.repository;

import java.math.BigDecimal;
import java.util.Map;

public record WalletStatistics(
    long totalCount,
    long activeCount,
    long frozenCount,
    BigDecimal totalBalance,
    Map<String, Long> chainTypeCount
) {
}

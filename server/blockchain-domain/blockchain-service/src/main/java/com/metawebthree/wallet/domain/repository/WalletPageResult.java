package com.metawebthree.wallet.domain.repository;

import com.metawebthree.wallet.domain.entity.Wallet;
import java.util.List;

public record WalletPageResult(List<Wallet> records, long total) {
}

package com.metawebthree.wallet.interfaces.admin;

import com.metawebthree.common.annotations.RequirePermission;
import com.metawebthree.common.dto.ApiResponse;
import com.metawebthree.wallet.application.query.WalletTransactionQueryService;
import com.metawebthree.wallet.domain.model.WalletPermission;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

import java.util.Map;

@RestController
@RequestMapping("/api/admin/wallet/{walletId}/transactions")
public class WalletTransactionAdminController {
    private final WalletTransactionQueryService queryService;

    public WalletTransactionAdminController(WalletTransactionQueryService queryService) {
        this.queryService = queryService;
    }

    @GetMapping
    @RequirePermission(WalletPermission.WALLET_ADMIN)
    public ApiResponse<Map<String, Object>> list(
            @PathVariable Long walletId,
            @RequestParam(defaultValue = "1") Integer pageNum,
            @RequestParam(defaultValue = "10") Integer pageSize) {
        return ApiResponse.success(queryService.list(walletId, pageNum, pageSize));
    }
}
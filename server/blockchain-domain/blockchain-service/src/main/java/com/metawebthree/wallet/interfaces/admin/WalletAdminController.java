package com.metawebthree.wallet.interfaces.admin;

import com.metawebthree.common.annotations.RequirePermission;
import com.metawebthree.common.dto.ApiResponse;
import com.metawebthree.wallet.application.command.WalletCommandService;
import com.metawebthree.wallet.application.dto.WalletDTO;
import com.metawebthree.wallet.application.query.WalletQueryService;
import com.metawebthree.wallet.domain.model.WalletPermission;
import org.springframework.web.bind.annotation.*;

import java.util.Map;

@RestController
@RequestMapping("/api/admin/wallet")
public class WalletAdminController {

    private final WalletQueryService queryService;
    private final WalletCommandService commandService;

    public WalletAdminController(WalletQueryService queryService, WalletCommandService commandService) {
        this.queryService = queryService;
        this.commandService = commandService;
    }

    @GetMapping("/list")
    @RequirePermission(WalletPermission.WALLET_ADMIN)
    public ApiResponse<Map<String, Object>> listWallets(
            @RequestParam(defaultValue = "1") Integer pageNum,
            @RequestParam(defaultValue = "10") Integer pageSize,
            @RequestParam(required = false) String userId,
            @RequestParam(required = false) String chainType,
            @RequestParam(required = false) String status) {
        return ApiResponse.success(queryService.listWallets(pageNum, pageSize, userId, chainType, status));
    }

    @GetMapping("/{id}")
    @RequirePermission(WalletPermission.WALLET_ADMIN)
    public ApiResponse<WalletDTO> getWalletById(@PathVariable Long id) {
        return ApiResponse.success(queryService.getById(id));
    }

    @GetMapping("/statistics")
    @RequirePermission(WalletPermission.WALLET_ADMIN)
    public ApiResponse<Map<String, Object>> getStatistics() {
        return ApiResponse.success(queryService.getStatistics());
    }

    @PostMapping("/{id}/freeze")
    @RequirePermission(WalletPermission.WALLET_ADMIN)
    public ApiResponse<WalletDTO> freezeWallet(@PathVariable Long id) {
        return ApiResponse.success(commandService.freeze(id));
    }

    @PostMapping("/{id}/unfreeze")
    @RequirePermission(WalletPermission.WALLET_ADMIN)
    public ApiResponse<WalletDTO> unfreezeWallet(@PathVariable Long id) {
        return ApiResponse.success(commandService.unfreeze(id));
    }
}

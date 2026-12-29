package com.metawebthree.wallet.interfaces.admin;

import com.metawebthree.common.annotations.RequirePermission;
import com.metawebthree.common.constants.HeaderConstants;
import com.metawebthree.common.dto.ApiResponse;
import com.metawebthree.wallet.application.command.WalletCommandService;
import com.metawebthree.wallet.application.dto.WalletDTO;
import com.metawebthree.wallet.application.query.WalletQueryService;
import com.metawebthree.wallet.domain.model.WalletPermission;
import org.springframework.web.bind.annotation.*;

import java.math.BigDecimal;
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

    @PostMapping
    @RequirePermission(WalletPermission.WALLET_ADMIN)
    public ApiResponse<WalletDTO> createWallet(@RequestBody Map<String, String> request) {
        return ApiResponse.success(commandService.createWallet(
            request.get("userId"),
            request.get("chainType"),
            request.get("address")
        ));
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

    @PostMapping("/{id}/deposit")
    @RequirePermission(WalletPermission.WALLET_ADMIN)
    public ApiResponse<WalletDTO> deposit(@PathVariable Long id,
                                          @RequestBody Map<String, BigDecimal> request,
                                          @RequestHeader(HeaderConstants.USER_ID) String operatorId) {
        return ApiResponse.success(commandService.depositAsAdmin(id, request.get("amount"), operatorId));
    }

    @PostMapping("/{id}/withdraw")
    @RequirePermission(WalletPermission.WALLET_ADMIN)
    public ApiResponse<WalletDTO> withdraw(@PathVariable Long id,
                                           @RequestBody Map<String, BigDecimal> request,
                                           @RequestHeader(HeaderConstants.USER_ID) String operatorId) {
        return ApiResponse.success(commandService.withdrawAsAdmin(id, request.get("amount"), operatorId));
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
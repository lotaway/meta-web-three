package com.metawebthree.wallet.interfaces.controller;

import com.metawebthree.common.annotations.RequirePermission;
import com.metawebthree.wallet.application.command.WalletCommandService;
import com.metawebthree.wallet.application.dto.WalletDTO;
import com.metawebthree.wallet.application.query.WalletQueryService;
import com.metawebthree.wallet.domain.model.WalletPermission;
import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;

import java.math.BigDecimal;
import java.util.List;
import java.util.Map;

@RestController
@RequestMapping("/api/v1/wallets")
public class WalletController {

    private final WalletCommandService commandService;
    private final WalletQueryService queryService;

    public WalletController(WalletCommandService commandService, WalletQueryService queryService) {
        this.commandService = commandService;
        this.queryService = queryService;
    }

    @PostMapping
    @RequirePermission(WalletPermission.WALLET_ADMIN)
    public ResponseEntity<WalletDTO> createWallet(@RequestBody Map<String, String> request) {
        WalletDTO wallet = commandService.createWallet(
            request.get("userId"),
            request.get("chainType"),
            request.get("address")
        );
        return ResponseEntity.status(HttpStatus.CREATED).body(wallet);
    }

    @GetMapping
    @RequirePermission(WalletPermission.WALLET_ADMIN)
    public ResponseEntity<List<WalletDTO>> listWallets(
            @RequestParam(required = false) String userId,
            @RequestParam(required = false) String chainType,
            @RequestParam(required = false) String status) {
        return ResponseEntity.ok(queryService.findWallets(userId, chainType, status));
    }

    @GetMapping("/{id}")
    @RequirePermission(WalletPermission.WALLET_ADMIN)
    public ResponseEntity<WalletDTO> getWallet(@PathVariable Long id) {
        return ResponseEntity.ok(queryService.getById(id));
    }

    @PostMapping("/{id}/deposit")
    @RequirePermission(WalletPermission.WALLET_ADMIN)
    public ResponseEntity<WalletDTO> deposit(@PathVariable Long id, @RequestBody Map<String, BigDecimal> request) {
        return ResponseEntity.ok(commandService.depositAsAdmin(id, request.get("amount")));
    }

    @PostMapping("/{id}/withdraw")
    @RequirePermission(WalletPermission.WALLET_ADMIN)
    public ResponseEntity<WalletDTO> withdraw(@PathVariable Long id, @RequestBody Map<String, BigDecimal> request) {
        return ResponseEntity.ok(commandService.withdrawAsAdmin(id, request.get("amount")));
    }

    @PostMapping("/{id}/freeze")
    @RequirePermission(WalletPermission.WALLET_ADMIN)
    public ResponseEntity<WalletDTO> freeze(@PathVariable Long id) {
        return ResponseEntity.ok(commandService.freeze(id));
    }

    @PostMapping("/{id}/activate")
    @RequirePermission(WalletPermission.WALLET_ADMIN)
    public ResponseEntity<WalletDTO> activate(@PathVariable Long id) {
        return ResponseEntity.ok(commandService.unfreeze(id));
    }
}

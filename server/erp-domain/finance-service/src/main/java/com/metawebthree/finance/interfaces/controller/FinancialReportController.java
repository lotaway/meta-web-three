package com.metawebthree.finance.interfaces.controller;

import com.metawebthree.common.annotations.RequirePermission;
import com.metawebthree.common.ERPPermissions;
import com.metawebthree.common.dto.ApiResponse;
import com.metawebthree.finance.application.export.FinancialReportExportService;
import com.metawebthree.finance.application.query.FinancialReportQueryService;
import org.springframework.format.annotation.DateTimeFormat;
import org.springframework.http.ContentDisposition;
import org.springframework.http.HttpHeaders;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;

import java.nio.charset.StandardCharsets;
import java.time.LocalDateTime;
import java.util.Map;

@RestController
@RequestMapping("/api/finance/reports")
public class FinancialReportController {

    private final FinancialReportQueryService reportService;
    private final FinancialReportExportService exportService;

    public FinancialReportController(
            FinancialReportQueryService reportService,
            FinancialReportExportService exportService) {
        this.reportService = reportService;
        this.exportService = exportService;
    }

    @RequirePermission(ERPPermissions.FINANCIAL_REPORT_READ)
    @GetMapping("/balance-sheet")
    public ResponseEntity<ApiResponse<Map<String, Object>>> getBalanceSheet(
            @RequestParam @DateTimeFormat(iso = DateTimeFormat.ISO.DATE_TIME) LocalDateTime asOfDate) {
        return ResponseEntity.ok(ApiResponse.success(reportService.getBalanceSheet(asOfDate)));
    }

    @RequirePermission(ERPPermissions.FINANCIAL_REPORT_READ)
    @GetMapping("/income-statement")
    public ResponseEntity<ApiResponse<Map<String, Object>>> getIncomeStatement(
            @RequestParam @DateTimeFormat(iso = DateTimeFormat.ISO.DATE_TIME) LocalDateTime startDate,
            @RequestParam @DateTimeFormat(iso = DateTimeFormat.ISO.DATE_TIME) LocalDateTime endDate) {
        return ResponseEntity.ok(ApiResponse.success(reportService.getIncomeStatement(startDate, endDate)));
    }

    @RequirePermission(ERPPermissions.FINANCIAL_REPORT_READ)
    @GetMapping("/trial-balance")
    public ResponseEntity<ApiResponse<Map<String, Object>>> getTrialBalance(
            @RequestParam @DateTimeFormat(iso = DateTimeFormat.ISO.DATE_TIME) LocalDateTime asOfDate) {
        return ResponseEntity.ok(ApiResponse.success(reportService.getTrialBalance(asOfDate)));
    }

    @RequirePermission(ERPPermissions.FINANCIAL_REPORT_READ)
    @GetMapping(value = "/balance-sheet/export", produces = "text/csv")
    public ResponseEntity<byte[]> exportBalanceSheet(
            @RequestParam @DateTimeFormat(iso = DateTimeFormat.ISO.DATE_TIME) LocalDateTime asOfDate) {
        return csvResponse("balance-sheet.csv", exportService.exportBalanceSheet(asOfDate));
    }

    @RequirePermission(ERPPermissions.FINANCIAL_REPORT_READ)
    @GetMapping(value = "/income-statement/export", produces = "text/csv")
    public ResponseEntity<byte[]> exportIncomeStatement(
            @RequestParam @DateTimeFormat(iso = DateTimeFormat.ISO.DATE_TIME) LocalDateTime startDate,
            @RequestParam @DateTimeFormat(iso = DateTimeFormat.ISO.DATE_TIME) LocalDateTime endDate) {
        return csvResponse("income-statement.csv", exportService.exportIncomeStatement(startDate, endDate));
    }

    @RequirePermission(ERPPermissions.FINANCIAL_REPORT_READ)
    @GetMapping(value = "/trial-balance/export", produces = "text/csv")
    public ResponseEntity<byte[]> exportTrialBalance(
            @RequestParam @DateTimeFormat(iso = DateTimeFormat.ISO.DATE_TIME) LocalDateTime asOfDate) {
        return csvResponse("trial-balance.csv", exportService.exportTrialBalance(asOfDate));
    }

    private ResponseEntity<byte[]> csvResponse(String filename, byte[] content) {
        return ResponseEntity.ok()
            .header(HttpHeaders.CONTENT_DISPOSITION,
                ContentDisposition.attachment().filename(filename, StandardCharsets.UTF_8).build().toString())
            .contentType(MediaType.parseMediaType("text/csv;charset=UTF-8"))
            .body(content);
    }
}
